"""Road surface smoothness, vertical alignment, and potholes."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.sim.physics import Terrain
from src.sim.roads import plan as road_cfg
from src.sim.roads.alignment import road_class_for_lanes
from src.sim.roads.build import apply_plan
from src.sim.roads.plan import generate_plan, generate_surface_features


def _build_road(seed: int):
    np.random.seed(seed)  # Terrain draws its hills from the global generator
    rng = np.random.default_rng(seed)
    terrain = Terrain(res=120)
    path, plan = generate_plan(terrain, rng=rng)
    apply_plan(terrain, path, plan, rng=rng)
    return terrain, path, plan


def _straight_road(features=None, lanes: int = 2):
    np.random.seed(0)
    terrain = Terrain(res=120)
    terrain.heights[:] = 0.0
    x = terrain.width * 0.5
    path = [(x, float(z)) for z in np.arange(20.0, 220.0, 2.0)]
    plan = {
        "lane_width": 3.5,
        "lanes": lanes,
        "shoulder": 1.0,
        "road_height": 0.2,
        "cross_pitch": math.radians(2.0),
        "ditch_width": 2.0,
        "ditch_depth": 0.3,
        "road_friction": 1.0,
        "surface_features": features or [],
    }
    apply_plan(terrain, path, plan)
    return terrain, x


@pytest.mark.slow
@pytest.mark.parametrize("seed", [2, 3, 5])
def test_wheel_tracks_have_no_kinks(seed: int):
    """Rolling along a wheel track, the road's slope never jumps (no plank edges)."""
    terrain, _, _ = _build_road(seed)
    surface = terrain.road_surface
    step = 0.05
    stations = np.arange(10.0, surface._s[-1] - 10.0, step)
    for offset in (0.0, 1.5, -1.5):
        heights = []
        for s in stations:
            x, _, z = surface.point_at(float(s), offset)
            heights.append(terrain.get_height(x, z, include_features=False))
        heights = np.array(heights, dtype=float)
        assert np.isfinite(heights).all()
        kinks = np.abs(np.diff(np.diff(heights) / step))
        assert math.degrees(float(kinks.max())) < 0.2


@pytest.mark.slow
@pytest.mark.parametrize("seed", [1, 2, 3, 5, 8])
def test_grades_follow_the_road_class(seed: int):
    """Grades stay within the class limit, apart from an occasional steep hill."""
    terrain, _, plan = _build_road(seed)
    design = terrain.road_design
    grade = np.abs(np.gradient(design["surface"], design["s"]))
    spec = road_cfg.VERTICAL_ALIGNMENT[road_class_for_lanes(plan["lanes"])]
    assert design["max_grade"] == pytest.approx(spec["max_grade"])

    steep = np.zeros(len(grade), dtype=bool)
    # The limit eases in over the ramp, and rounding the crests spreads it a little further.
    reach = road_cfg.STEEP_SECTION_RAMP + 3.0 * spec["smooth"]
    for section in design["steep_sections"]:
        assert spec["steep_grade"][0] <= section["max_grade"] <= spec["steep_grade"][1]
        steep |= (design["s"] >= section["start_s"] - reach) & (design["s"] <= section["end_s"] + reach)
        assert grade[steep].max() <= section["max_grade"] + 1e-6
    assert grade[~steep].max() <= spec["max_grade"] + 1e-6


@pytest.mark.slow
def test_steep_hills_are_the_exception():
    """Most roads have no steep section; some do."""
    counts = []
    for seed in range(12):
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        terrain = Terrain(res=120)
        path, plan = generate_plan(terrain, rng=rng)
        apply_plan(terrain, path, plan, rng=rng)
        counts.append(len(terrain.road_design["steep_sections"]))
    assert 0 < sum(counts) < len(counts) / 2


def test_surface_features_are_deterministic():
    """The same road always gets the same potholes, and different roads differ."""
    _, path_a, plan_a = _build_road(5)
    _, path_b, plan_b = _build_road(5)
    assert plan_a["surface_features"] == plan_b["surface_features"]

    worn = generate_surface_features(path_a, 2, 3.2, "asphalt", road_cfg.BUMP_MAX, road_cfg.HOLE_MAX)
    again = generate_surface_features(path_a, 2, 3.2, "asphalt", road_cfg.BUMP_MAX, road_cfg.HOLE_MAX)
    assert worn == again
    assert {f["kind"] for f in worn} >= {"pothole", "bump"}
    half_road = 3.2
    for feature in worn:
        assert feature["s"] >= road_cfg.FEATURE_CLEAR_START
        if feature["kind"] != "ridge":
            assert abs(feature["offset"]) + 0.5 * feature["width"] <= half_road + 1e-6

    shifted = [(x + 1.0, z) for x, z in path_a]
    other = generate_surface_features(shifted, 2, 3.2, "asphalt", road_cfg.BUMP_MAX, road_cfg.HOLE_MAX)
    assert other != worn


def test_road_wear_sets_how_many_features():
    """A pristine road is clean (but for its manhole covers, which are not wear); highways are
    less worn than rural roads."""
    _, path, _ = _build_road(3)

    def worn(*args):
        return [f for f in generate_surface_features(path, *args) if f["kind"] != "manhole"]

    assert worn(2, 3.2, "asphalt", 0.0, 0.0) == []
    rural = worn(2, 3.2, "asphalt", road_cfg.BUMP_MAX, road_cfg.HOLE_MAX)
    highway = worn(6, 3.2, "asphalt", road_cfg.BUMP_MAX, road_cfg.HOLE_MAX)
    assert len(rural) > len(highway) > 0


def test_pothole_lowers_the_road_only_where_it_is():
    pothole = {"kind": "pothole", "s": 100.0, "offset": 1.2, "length": 0.8, "width": 0.6,
               "height": -0.06, "edge": 0.3}
    terrain, x = _straight_road([pothole])
    clean, _ = _straight_road([])
    surface = terrain.road_surface

    px, smooth_y, pz = surface.point_at(100.0, 1.2)
    assert terrain.get_height(px, pz) == pytest.approx(smooth_y - 0.06, abs=1e-6)
    assert terrain.get_height(px, pz, include_features=False) == pytest.approx(smooth_y, abs=1e-9)
    assert terrain.get_height(px, pz, include_features=False) == pytest.approx(
        clean.get_height(px, pz), abs=1e-9
    )
    # Just outside the rim, and in the other wheel track, the road is untouched.
    for s, offset in ((100.5, 1.2), (100.0, 1.6), (100.0, -1.2)):
        qx, qy, qz = surface.point_at(s, offset)
        assert terrain.get_height(qx, qz) == pytest.approx(qy, abs=1e-9)
    # The road's slope ignores the hole, so the tyre is not shoved sideways.
    edge_x, _, edge_z = surface.point_at(100.0, 1.2 + 0.25)
    assert np.allclose(terrain.get_normal(edge_x, edge_z), clean.get_normal(edge_x, edge_z))
    station, offset = surface.locate(px, pz)
    assert station == pytest.approx(100.0, abs=1e-6)
    assert offset == pytest.approx(1.2, abs=1e-6)


def test_tyre_bridges_a_small_pothole_but_drops_into_a_long_one():
    radius = 0.33
    small = {"kind": "pothole", "s": 80.0, "offset": 1.0, "length": 0.3, "width": 0.3,
             "height": -0.08, "edge": 0.2}
    long_hole = {"kind": "pothole", "s": 120.0, "offset": 1.0, "length": 1.6, "width": 0.8,
                 "height": -0.08, "edge": 0.2}
    terrain, _ = _straight_road([small, long_hole])
    surface = terrain.road_surface

    x, y, z = surface.point_at(80.0, 1.0)
    assert terrain.get_height(x, z) == pytest.approx(y - 0.08, abs=1e-6)
    drop = y - terrain.get_contact_height(x, z, 0.0, 10.0, radius)
    # A 0.3 m hole only lets the tyre sag as far as its curve fits between the rims.
    sag = radius - math.sqrt(radius**2 - 0.15**2)
    assert drop == pytest.approx(sag, abs=0.005)
    assert drop < 0.05

    x, y, z = surface.point_at(120.0, 1.0)
    assert y - terrain.get_contact_height(x, z, 0.0, 10.0, radius) == pytest.approx(0.08, abs=1e-6)

    # Away from any feature the tyre sits on the road itself.
    x, y, z = surface.point_at(50.0, 1.0)
    assert terrain.get_contact_height(x, z, 0.0, 10.0, radius) == pytest.approx(y, abs=1e-9)


def test_bump_lifts_the_tyre_before_the_axle_reaches_it():
    bump = {"kind": "bump", "s": 100.0, "offset": 0.0, "length": 1.0, "width": 3.0,
            "height": 0.05, "edge": 0.15}
    terrain, _ = _straight_road([bump])
    surface = terrain.road_surface
    x, y, z = surface.point_at(100.0 - 0.53, 0.0)
    assert terrain.get_height(x, z) == pytest.approx(y, abs=1e-9)
    assert terrain.get_contact_height(x, z, 0.0, 10.0, 0.33) > y + 0.02


def test_a_sunken_stretch_of_road_is_not_coloured_like_the_inside_of_a_pothole():
    """Only a hole broken through the surface shows the dark base; a dip from kerb to kerb is still asphalt."""
    from src.sim.roads.build import _relief_cell_vertices

    hole = {"kind": "pothole", "s": 80.0, "offset": 1.0, "length": 0.9, "width": 0.8, "height": -0.06,
            "edge": 0.3, "rough": 0.3, "phase": 1.0}
    dip = {"kind": "ridge", "s": 120.0, "offset": 0.0, "length": 1.2, "width": 60.0, "height": -0.04, "edge": 1.0}
    terrain, _ = _straight_road([hole, dip])
    surface = terrain.road_surface
    road = (0.5, 0.5, 0.5, 1.0)

    def colours(s: float, offset: float) -> np.ndarray:
        corners = [(0.0, 0.0, 0.0), (0.0, 0.0, 2.0), (2.0, 0.0, 0.0), (2.0, 0.0, 2.0)]
        along = np.array([1.0, 0.0])
        verts = _relief_cell_vertices(surface, corners, (s - 1.0, s + 1.0), (offset - 1.0, offset + 1.0), along, along, 0.1, road)
        return verts[:, 3:6]

    assert colours(80.0, 1.0).min() < 0.25           # the floor of the hole
    assert colours(120.0, 0.0).min() == pytest.approx(0.5, abs=1e-6)
    _, _, broken = surface.feature_heights(np.array([80.0, 120.0]), np.array([1.0, 0.0]), holes=True)
    assert broken[0] == pytest.approx(0.06, abs=1e-6) and broken[1] == 0.0

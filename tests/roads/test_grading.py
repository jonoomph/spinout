"""Road embankment height and terrain grading."""

from __future__ import annotations

import numpy as np
import pytest

from src.sim.physics import Terrain
from src.sim.roads import plan as road_cfg
from src.sim.roads.build import apply_plan
from src.sim.roads.plan import generate_plan


def _build_road(seed: int):
    np.random.seed(seed)  # Terrain draws its hills from the global generator
    rng = np.random.default_rng(seed)
    terrain = Terrain(res=120)
    path, plan = generate_plan(terrain, rng=rng)
    apply_plan(terrain, path, plan, rng=rng)
    return terrain, plan


def _inside(terrain, point) -> bool:
    return 1.0 < point[0] < terrain.width - 1.0 and 1.0 < point[1] < terrain.height - 1.0


@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 1, 3, 8])
def test_road_sits_on_graded_ground(seed: int):
    """The deck is only its embankment above the ground beside it, with gentle side slopes."""
    terrain, plan = _build_road(seed)
    surface = terrain.road_surface
    half, shoulder = surface.half_road, surface.shoulder
    embankment = plan["embankment"]

    drops, steps, poke = [], [], []
    for info in surface.sample_info[::20]:
        center, normal = info["center"], info["nrm2"]
        for side in (-1.0, 1.0):
            edge = center + normal * side * (half - 0.05)
            beside = center + normal * side * (half + shoulder + 4.0)
            if not (_inside(terrain, edge) and _inside(terrain, beside)):
                continue
            edge_height = terrain.get_height(edge[0], edge[1])
            drops.append(edge_height - terrain.get_height(beside[0], beside[1]))
            poke.append(terrain.get_height(edge[0], edge[1], include_roads=False) - edge_height)
            previous = edge_height
            for distance in np.arange(1.0, 25.0, 1.0):
                point = center + normal * side * (half + distance)
                if not _inside(terrain, point):
                    break
                height = terrain.get_height(point[0], point[1])
                steps.append(abs(height - previous))
                previous = height

    assert drops, "no road samples inside the map"
    # A few metres off the shoulder the ground is the embankment height below
    # the deck edge (plus the kerb drop), not a multi-metre cliff.
    assert np.percentile(drops, 99) < embankment + road_cfg.CURB_HEIGHT + 0.6
    # The heightmap never pokes up through the deck.
    assert max(poke) <= 0.0
    # No cliffs beside the road: under 1.2 m of height change per metre.
    assert max(steps) < 1.2
    assert np.percentile(steps, 95) < 0.6


@pytest.mark.slow
def test_road_class_sets_embankment_height():
    """Rural roads are level with the ground, highways are highest, raised roads are rare."""
    heights: dict[str, list[float]] = {}
    raised = 0
    count = 60
    for seed in range(count):
        np.random.seed(seed)
        terrain = Terrain(res=40)
        _, plan = generate_plan(terrain, rng=np.random.default_rng(seed))
        if "raised" in plan["road_class"]:
            raised += 1
            assert plan["embankment"] <= road_cfg.RAISED_ROAD_HEIGHT[1]
            continue
        heights.setdefault(plan["road_class"], []).append(plan["embankment"])

    assert max(heights["rural"]) <= 0.15
    assert max(heights["arterial"]) <= 0.5
    assert max(heights["highway"]) <= 1.2
    assert np.mean(heights["rural"]) < np.mean(heights["arterial"]) < np.mean(heights["highway"])
    assert raised <= count * 0.25

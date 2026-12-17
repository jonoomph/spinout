"""The ground beside a road is as solid as it is drawn.

A road answers for the height of a graded strip well beyond its pavement.  Ground left or built
higher than that strip (a hillside, the plot of a house) is drawn at its own height: a car that
leaves the road there climbs it, and does not drive on through under the grass.
"""

import contextlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scenes import make  # noqa: E402


@contextlib.contextmanager
def _a_mound(left):
    """The straight flat road with a 2 m mound of earth ``left`` of its middle (None: out on its right verge)."""
    env = make("test_flat")
    terrain = env.terrain
    if left is None:
        # Out on the verge the road still answers for, a couple of metres short of its end.
        left = -(terrain.road_surface.parts[0]._outer_limit - 2.0)
    x, z = (float(v) for v in env.scenario.point(150.0, left))
    xs = np.arange(terrain.res_x)[:, None] * terrain.cell_size_x
    zs = np.arange(terrain.res_z)[None, :] * terrain.cell_size_z
    before = terrain.heights
    terrain.heights = before + 2.0 * np.exp(-(((xs - x) ** 2 + (zs - z) ** 2) / 2.0 ** 2))
    terrain.__dict__.pop("_normals", None)
    try:
        yield env, terrain, (x, z)
    finally:
        terrain.heights = before          # the world is shared by every scene of a run
        terrain.__dict__.pop("_normals", None)


def test_ground_raised_beside_the_road_is_where_a_car_stands():
  with _a_mound(None) as (env, terrain, (x, z)):
    drawn = terrain._height_from_grid(x, z)
    assert drawn > 1.0
    assert terrain.road_surface.height_at(x, z) is not None, "the road's verge reaches this far"
    assert abs(terrain.get_height(x, z) - drawn) < 0.05
    assert abs(terrain.get_contact_height(x, z, 5.0, 0.0, 0.33) - drawn) < 0.05
    # ...and up the side of it, all the way: never more than a tyre's sink below what is drawn.
    for d in np.linspace(-6.0, 6.0, 41):
        assert terrain.get_height(x + d, z) > terrain._height_from_grid(x + d, z) - 0.05
        assert terrain.get_height(x, z + d) > terrain._height_from_grid(x, z + d) - 0.05


def test_the_pavement_is_the_road_whatever_the_ground_says():
  with _a_mound(0.0) as (env, terrain, _):       # the same mound, heaped on the road itself
    for left in (-1.5, 0.0, 1.5):
        x, z = (float(v) for v in env.scenario.point(150.0, left))
        assert terrain._height_from_grid(x, z) > 0.7
        assert abs(terrain.get_height(x, z) - terrain.get_height(*env.scenario.point(100.0, left))) < 0.1


def test_a_road_by_the_edge_of_the_map_has_a_verge_of_finite_height():
    """A road near the map's edge grades a verge that reaches past it: that ground is the edge's.

    Off the map the ground was minus infinity, and the height beside such a road came out NaN.
    """
    import math

    from src.sim.environment import Environment

    env = Environment({"seed": 849819, "traffic": None, "realtime": False, "trails": False}, mode="train")
    env.reset(seed=849819)
    surface = env.terrain.road_surface
    assert all(math.isfinite(h) for part in surface.parts for row in part._rel for h in row)
    assert math.isfinite(env.terrain.get_height(559.0, 104.91379951553414))

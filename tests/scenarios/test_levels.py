"""The scenario levels, driven by the built-in planner (see src/sim/scenario.py).

Each runs headless and as fast as it computes; with ``VISUALIZE=1`` the
levels are driven in a window, in real time.
"""

import os

import pytest

VISUALIZE = os.environ.get("VISUALIZE", "0") not in ("", "0")
if not VISUALIZE:
    os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")

from src.sim import scenario as scenarios
from src.sim.environment import Environment
from src.sim.scenario import Level, Thing, Walker
from src.sim.truth import THING, FairPlay, TruthView
from tools.scenarios import run


@pytest.mark.slow
@pytest.mark.parametrize("name, gentlest", [("cones", 2.5), ("crossing", 8.5), ("crowd", 3.5), ("traffic", 3.5)])
def test_level_is_passed_without_touching_anyone_or_anything(name, gentlest):
    result = run(name, seed=0, watch=VISUALIZE)
    assert result["passed"], result
    assert result["crash"] is None
    assert result["closest"] >= 0.5, result
    assert result["squeezed"] == 0.0, result
    # Cones and a crowd are driven gently; only someone running out late needs hard braking.
    assert result["hardest_brake"] <= gentlest, result


def _env(level: Level, monkeypatch) -> Environment:
    monkeypatch.setitem(scenarios.LEVELS, "test", lambda seed: level)
    env = Environment({"seed": 0, "scenario": "test", "dt": 0.01, "substeps": 3, "realtime": False}, mode="train")
    env.reset(seed=0)
    return env


def test_places_are_along_and_left_of_the_cars_lane(monkeypatch):
    level = Level("test", things=[Thing("cone", 40.0, 2.0)], walkers=[Walker(30.0, -3.0, -3.0)])
    env = _env(level, monkeypatch)
    for _ in range(20):
        env.step(None, [])
    known = TruthView(FairPlay(reaction_s=0.0)).look(env)
    cone = known.take(known.kind == THING)
    person = known.take(known.kind == 5)
    start = env.scenario.result(env)["reached"]
    nose = 0.5 * env.car.dimensions["length"]
    assert cone.centre_left[0] == pytest.approx(2.0, abs=0.3)
    assert cone.centre_ahead[0] == pytest.approx(40.0 - start - nose, abs=1.0)
    assert person.centre_left[0] == pytest.approx(-3.0, abs=0.3)


@pytest.mark.slow
def test_no_one_walks_into_the_side_of_the_car(monkeypatch):
    # The car stands still; someone crosses right where it is.
    level = Level("test", walkers=[Walker(15.0, -4.0, 7.5, speed=1.4, go=100.0)], limit=20.0)
    env = _env(level, monkeypatch)
    for _ in range(int(10.0 / env.dt)):
        env.step(None, [])
    result = env.scenario.result(env)
    assert result["crash"] is None
    assert 0.0 <= result["closest"] < 0.6                     # walked up to the car, and waited
    assert env.scenario.at[0] < -0.5                          # still on the near side of it

"""Vehicle lamps: how bright, what tint, and which do not work."""

import numpy as np

from src.sim.actors.vehicles import random_lamps, random_vehicle_spec
from src.sim.carmodel import lamp_masks, light_lamps
from src.sim.traffic.render import HEAD_SIGNAL, HEADLIGHT, TAIL_SIGNAL, TAILLIGHT, _lamps


def _many(player: bool, n: int = 4000):
    return [random_lamps(np.random.default_rng([seed, 7]), player=player) for seed in range(n)]


def test_headlamps_run_from_dim_orange_to_bright_white():
    lamps = _many(False, 1000)
    levels = np.array([l["head_level"] for l in lamps])
    warm = np.array([l["headlight"][2] / l["headlight"][0] for l in lamps])
    assert levels.min() < 0.55 and levels.max() > 0.95
    assert warm.min() < 0.6 and warm.max() > 0.95
    # The whitest are the brightest.
    assert levels[warm > 0.95].mean() > levels[warm < 0.8].mean() + 0.2


def test_brake_lamps_are_brighter_than_tail_lamps():
    for l in _many(False, 500):
        assert 0.2 < l["tail_level"] < 0.56 < 0.8 < l["brake_level"] <= 1.0


def test_some_traffic_has_lamps_out_but_never_a_tail_lamp():
    lamps = _many(False)
    out = [set(l["lights_out"]) for l in lamps]
    one_head = np.mean([len(o & {"head_left", "head_right"}) == 1 for o in out])
    both_heads = np.mean([{"head_left", "head_right"} <= o for o in out])
    brake = np.mean([bool(o & {"brake_left", "brake_right"}) for o in out])
    assert 0.035 < one_head < 0.065 and 0.003 < both_heads < 0.02
    assert 0.045 < brake < 0.09
    assert not any(name.startswith("tail") for o in out for name in o)


def test_the_players_car_keeps_its_tail_and_brake_lamps_and_one_headlamp():
    out = [set(l["lights_out"]) for l in _many(True)]
    assert all(len(o) <= 1 and o <= {"head_left", "head_right"} for o in out)
    assert 0.035 < np.mean([bool(o) for o in out]) < 0.065


def test_a_broken_lamp_gives_no_light_in_the_traffic_mesh():
    spec = random_vehicle_spec(3, "sedan")
    tri = np.zeros((12, 12), dtype="f4")
    tri[0:3, 0], tri[3:6, 0], tri[6:9, 0], tri[9:12, 0] = -0.7, 0.7, -0.7, 0.7
    tri[0:3, 10], tri[3:6, 10], tri[6:9, 10], tri[9:12, 10] = HEAD_SIGNAL, HEADLIGHT, TAIL_SIGNAL, TAILLIGHT
    from dataclasses import replace

    lit = _lamps(tri.copy(), replace(spec, lights_out=("head_left", "brake_right")))
    assert np.all(lit[0:3, 6:9] == 0.0) and np.all(lit[3:6, 6:9] > 0.3)
    assert np.allclose(lit[3:6, 6:9], np.asarray(spec.headlight) * spec.head_level)
    assert np.allclose(lit[6:9, 6:8], [spec.tail_level, spec.brake_level])
    assert np.allclose(lit[9:12, 6:8], [spec.tail_level, 0.0])


def test_the_players_brake_lamps_outshine_its_tail_lamps():
    import json
    from pathlib import Path

    from src.sim.carmodel import body_vertices, car_model
    from src.sim.physics import Car

    class Flat:
        width = height = 100.0

        def get_height(self, x, z):
            return 0.0

    spec = json.loads((Path(__file__).resolve().parents[2] / "data" / "cars.json").read_text())[0]
    car = Car(Flat(), spec)
    model = car_model(car)
    lamps = random_lamps(np.random.default_rng(1), player=True)
    lamps["lights_out"] = ("head_right",)
    tail = lamp_masks(model)["tail"]
    night = light_lamps(body_vertices(car, model), model, lamps, 1.0, False)
    braking = light_lamps(body_vertices(car, model), model, lamps, 1.0, True)
    day_brake = light_lamps(body_vertices(car, model), model, lamps, 0.0, True)
    assert tail.any()
    assert np.all(night[tail, 6] > 1.0) and np.all(braking[tail, 6] > night[tail, 6])
    assert np.all(day_brake[tail, 6] > 1.8)
    masks = lamp_masks(model)
    assert np.all(night[masks["head_left"], 6] > 1.0) and np.all(night[masks["head_right"], 6] < 1.0)

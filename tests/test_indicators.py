"""When a driver signals (src/sim/indicators.py), and the player's car does the same."""

from types import SimpleNamespace

import numpy as np

from src.sim.indicators import lit, route_signals, signal_at, turn_lead


def route(**kw):
    s = np.arange(0.0, 1001.0, 1.0)
    return SimpleNamespace(s=s, mph=np.full(len(s), 30.0), maneuvers=kw.get("maneuvers", []),
                           lane_changes=kw.get("lane_changes", []))


def test_a_turn_is_signalled_in_good_time_and_cancelled_once_made():
    spans = route_signals(route(maneuvers=[{"kind": "right", "s": 500.0, "end_s": 520.0}]))
    lead = turn_lead(30.0 * 0.44704)
    assert signal_at(spans, 500.0 - lead - 1.0) == 0
    assert signal_at(spans, 500.0 - lead + 1.0) == -1
    assert signal_at(spans, 510.0) == -1
    assert signal_at(spans, 521.0) == 0


def test_a_lane_change_is_signalled_its_way_and_going_straight_is_not():
    spans = route_signals(route(maneuvers=[{"kind": "straight", "s": 200.0}],
                                lane_changes=[{"s": 400.0, "end_s": 440.0, "side": "left"}]))
    assert signal_at(spans, 200.0) == 0
    assert signal_at(spans, 395.0) == 1 and signal_at(spans, 430.0) == 1 and signal_at(spans, 445.0) == 0


def test_joining_a_road_from_a_ramp_is_signalled_towards_it():
    spans = route_signals(route(maneuvers=[{"kind": "merge", "s": 600.0, "end_s": 670.0, "side": "left"}]))
    assert signal_at(spans, 500.0) == 0
    assert signal_at(spans, 590.0) == 1 and signal_at(spans, 640.0) == 1 and signal_at(spans, 675.0) == 0


def test_the_lamps_blink_lit_first():
    t = np.arange(0.0, 4.0, 0.01)
    on = lit(t)
    assert on[0] and 0.45 < on.mean() < 0.55
    assert 5 <= np.count_nonzero(np.diff(on.astype(int)) == 1) <= 6


def test_the_player_car_signals_with_its_corner_lamps():
    import json
    from pathlib import Path

    from src.sim.carmodel import SIGNAL_LIT, car_model, signal_lamps
    from src.sim.physics import Car

    class Flat:
        width = height = 100.0

        def get_height(self, x, z):
            return 0.0

    cars = json.loads((Path(__file__).resolve().parents[1] / "data" / "cars.json").read_text())
    for spec in cars:
        model = car_model(Car(Flat(), spec))
        lamps = signal_lamps(model)
        x = np.asarray(model.triangles)[:, 0]
        assert lamps["left"].any() and lamps["right"].any(), spec["model"]
        # Its +x is the car's right.
        assert (x[lamps["left"]] < 0).all() and (x[lamps["right"]] > 0).all()
    assert min(SIGNAL_LIT) > 1.0             # one over: a lamp that shines by itself

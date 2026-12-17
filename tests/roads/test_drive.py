"""The car drives itself through each kind of world: turns, stops and all."""

from __future__ import annotations

import os

import numpy as np
import pytest

from src.controllers.pid import PIDDriveController
from src.sim.environment import Environment

# Set VISUALIZE=1 to watch a drive in a window at real speed (run one test at a time).
VISUALIZE = bool(int(os.environ.get("VISUALIZE", "0")))
if VISUALIZE:
    from src.game import _prefer_native_display

    _prefer_native_display()


def _drive(template: str, seed: int, seconds: float):
    env = Environment(
        # (An empty road: this is about steering along the route, not round what lies in it.)
        {"seed": seed, "world": template, "weather": "dry", "dt": 0.01, "substeps": 3, "debris": "none",
         "parked": "none", "animals": "none"},
        mode="eval" if VISUALIZE else "train",
    )
    env.reset(seed=seed)
    if VISUALIZE:
        env.init_renderer()
    controller = PIDDriveController()
    controller.attach(env)
    env.attach_controller(controller)
    controller.enable()
    log = []
    while env.time < seconds:
        if VISUALIZE:
            import pygame

            env.step(None, pygame.event.get())
        else:
            env.step(None)
        projection = env._planner._last_projection
        # (How far the car is from the line it is steering along: the road's own, moved over
        # by whatever small correction the driver has made for a pothole.  Then that move.)
        planner = env._planner
        moved = float(planner.nudge_at(projection[0])) if planner.nudge is not None else 0.0
        log.append((env.time, projection[0], projection[1] - moved, env._telemetry.state.v_ego, float(env.car.steer), moved))
        route_end = env.world.route.length - 6.0  # the route itself stops short of the map edge
        if projection[0] > route_end and abs(log[-1][3]) < 0.1:
            break
    return env, np.array(log)


def _check_turns_are_steered_smoothly(route, log) -> int:
    """Each junction turn is one sweep of the wheel in and one back out.

    Returns the number of turns checked.  The steering is read at the
    controller's 10 Hz, from the stop line before the turn to well past it.
    """

    samples = log[::10]
    turns = 0
    for maneuver in route.maneuvers:
        if maneuver["kind"] not in ("left", "right"):
            continue
        turns += 1
        where = (samples[:, 1] > maneuver["s"] - 6.0) & (samples[:, 1] < maneuver["s"] + 32.0)
        steer = samples[where, 4]
        into = -1.0 if maneuver["kind"] == "right" else 1.0
        label = (maneuver["kind"], round(maneuver["s"]))
        # It does turn the wheel a good way, and the right way.
        assert (steer * into).max() > 0.4, label
        # Never flicks the wheel against the turn, going in or coming out.
        assert (steer * into).min() > -0.25, label
        # In and back out is twice the peak; a wobble adds travel on top.
        travel = np.abs(np.diff(steer)).sum()
        assert travel < 2.0 * np.abs(steer).max() + 1.6, label
        # No sawing: few real changes of direction of the wheel.
        step = np.diff(steer)
        reversals = np.sum((step[1:] * step[:-1] < 0) & (np.abs(step[1:]) > 0.05) & (np.abs(step[:-1]) > 0.05))
        assert reversals <= 4, label
        assert np.abs(samples[where, 2]).max() < 0.4, label
    return turns


def _check_wheel_is_still_at_rest(log) -> None:
    """Standing at a stop line the wheel does not rattle about."""

    stopped = np.abs(log[:, 3]) < 0.05
    moved = np.abs(np.diff(log[:, 4]))[stopped[1:] & stopped[:-1]]
    # Settling on its springs it may nudge the wheel once or twice; a rattle
    # would add up to many full sweeps.
    assert len(moved) and moved.sum() < 0.5


@pytest.mark.slow
@pytest.mark.parametrize("template,seed,seconds", [("town", 2, 260.0), ("interchange", 2, 240.0)])
def test_car_drives_the_whole_route(template, seed, seconds):
    env, log = _drive(template, seed, seconds)
    turns = _check_turns_are_steered_smoothly(env.world.route, log)
    if template == "town":
        # Left and right turns from a stop on two-lane streets.
        route = env.world.route
        signs = [s["s"] for s in route.stops if s["kind"] == "stop_sign"]
        from_a_stop = {
            m["kind"] for m in route.maneuvers if any(0.0 < m["s"] - s < 8.0 for s in signs)
        }
        assert {"left", "right"} <= from_a_stop and turns >= 4
    _check_wheel_is_still_at_rest(log)
    route = env.world.route
    kinds = {m["kind"] for m in route.maneuvers}
    assert kinds & {"left", "right", "exit"}, "pick a seed whose route turns"
    # It gets to the end and parks there.
    assert log[-1, 1] > route.length - 6.0
    assert abs(log[-1, 3]) < 0.15
    # It keeps to its line, through the turns too.
    assert np.abs(log[:, 2]).max() < 0.75
    # ...and the road is empty: its line is moved by no more than a small correction for a pothole.
    assert np.abs(log[:, 5]).max() < 0.9
    # It comes to rest at every stop sign, and never crosses a signal on red.
    for stop in env._planner.stops:
        if stop.kind == "end":
            continue
        assert stop.cleared and not stop.ran
        if stop.kind == "stop_sign":
            near = log[np.abs(log[:, 1] - stop.s) < 2.5]
            assert len(near) and np.abs(near[:, 3]).min() < 0.15
    # A relaxed drive: gentle acceleration and braking throughout.
    speed = np.convolve(log[:, 3], np.ones(30) / 30, mode="valid")
    accel = np.convolve(np.gradient(speed, 0.01), np.ones(30) / 30, mode="valid")
    assert accel.max() < 2.2 and accel.min() > -2.6


@pytest.mark.slow
def test_world_layout_can_be_chosen_and_repeats():
    a = Environment({"seed": 9, "world": "crossroad"}, mode="train")
    a.reset(seed=9)
    b = Environment({"seed": 9, "world": "crossroad"}, mode="train")
    b.reset(seed=9)
    assert a.world.network.template == "crossroad"
    assert np.array_equal(a.world.route.points, b.world.route.points)
    assert a.plan["stops"][-1]["kind"] == "end"
    assert np.allclose(a.car.body.pos, b.car.body.pos)


@pytest.mark.slow
def test_car_drives_round_a_lane_closure_without_touching_a_cone():
    from scipy.spatial import cKDTree

    from src.sim.roads.roadworks import CLOSURE_TAPER, closure_markers

    # Country seed 1: a lane of the route is shut about 370 m in.
    # (Nothing lying in the road: the car is to keep to its lane but for the closure.  On grass:
    # the seed's own ground is snow, which would put snow on the road.)
    env = Environment({"seed": 1, "world": "country", "weather": "dry", "dt": 0.01, "substeps": 3, "debris": 0,
                       "terrain": "grass"},
                      mode="train")
    env.reset(seed=1)
    world = env.world
    (closure,) = world.network.closures
    edge = world.network.edges[closure.edge]
    marks = np.array([edge.offset_point(s, off) for s, off, _ in closure_markers(world.built, closure, world.convention)])
    cones = cKDTree(marks)
    controller = PIDDriveController()
    controller.attach(env)
    env.attach_controller(controller)
    controller.enable()
    nearest, lane_error, past = np.inf, 0.0, False
    for _ in range(9000):
        env.step(None)
        pos = env.car.body.pos
        nearest = min(nearest, cones.query((float(pos[0]), float(pos[2])))[0])
        lane_error = max(lane_error, abs(env._planner._last_projection[1]))
        s, _ = edge.locate((float(pos[0]), float(pos[2])))
        if (s - closure.end_s) * closure.direction > 30.0:
            past = True
            break
    assert past, "the car never got beyond the closure"
    # Half a car's width is about 0.9 m: it passes with room to spare.
    assert nearest > 1.3
    assert lane_error < 0.6
    assert CLOSURE_TAPER > 30.0


def test_the_drive_is_over_at_the_end_of_the_route_before_the_edge_of_the_map():
    # Not parked in a live lane at the end of it, nor driven on off the edge of the world.
    env = Environment({"seed": 0, "world": "test_flat", "weather": "dry", "dt": 0.01, "substeps": 3, "debris": "none",
                       "traffic": {"vehicles": 0, "walkers": 0, "mix": "calm"}, "parked": "none"}, mode="train")
    env.reset(seed=0)
    controller = PIDDriveController()
    controller.attach(env)
    env.attach_controller(controller)
    controller.enable()
    route = env.world.route
    terminated = False
    while env.time < 120.0 and not terminated:
        _, _, terminated, _, _ = env.step(None)
    assert env.termination_reason == "route_end"
    assert env._planner._last_projection[0] > route.length - 20.0
    assert env.crash is None

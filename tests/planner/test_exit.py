"""Leaving a highway: into the exit lane at the speed of traffic, and only then slow down.

A driver does not brake in the flow of traffic and then change lanes; the
lane change is done at traffic speed and the slowing happens in the exit
lane and on the ramp.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.sim.planner import PlannerPreviewer
from src.sim.roads.world import build_world
from src.sim.speed_plan import solve_profile

SEEDS = range(6)


def _exits(seed):
    world = build_world(np.random.default_rng(seed), "interchange", buildings=False)
    planner = PlannerPreviewer()
    planner.set_plan(world.plan.get("drive_line"), world.plan.get("speed_limits"), world.plan)
    route = world.route
    exits = [m for m in route.maneuvers if m["kind"] == "exit"]
    moves = [c for c in route.lane_changes if c["reason"] == "exit"]
    return planner, exits, moves


def _speed_at(planner, cap, start, at):
    """The car's own plan, cruising from ``start`` under ``cap``: its speed at station ``at``."""
    grid = planner.speed_grid
    keep = (grid >= start) & (grid <= at + 600.0)
    plan = solve_profile(grid[keep], cap[keep], v0=float(cap[keep][0]), limits=planner.comfort)
    return float(np.interp(at, plan.s, plan.v))


@pytest.mark.slow
@pytest.mark.parametrize("seed", SEEDS)
def test_the_lane_change_for_an_exit_is_done_before_the_car_slows_for_it(seed):
    planner, exits, moves = _exits(seed)
    for move in moves:
        # The exit this lane change is for: the first one after it.
        exit_s = min((m["s"] for m in exits if m["s"] >= move["end_s"] - 1.0), default=None)
        if exit_s is None:
            continue
        # Only what the exit asks for: the posted highway limit up to it (its bends are
        # slowed for wherever they are), then the ramp's limit and bends after it.
        grid, cap = planner.speed_grid, planner.speed_cap
        exit_only = cap.copy()
        before = grid < exit_s
        exit_only[before] = [planner._speed_limit_at(float(s)) for s in grid[before]]
        cruise = planner._speed_limit_at(float(move["end_s"]))
        taking = _speed_at(planner, exit_only, move["s"] - 50.0, move["end_s"])
        assert taking >= 0.95 * cruise, (
            f"seed {seed}: braking for the exit at {exit_s:.0f} m before the lane change into it is done "
            f"({taking * 2.237:.0f} mph against {cruise * 2.237:.0f} mph at {move['end_s']:.0f} m)")


@pytest.mark.slow
def test_some_routes_take_an_exit_from_another_lane():
    assert any(_exits(seed)[2] for seed in SEEDS)

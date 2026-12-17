import math

import numpy as np
import pytest

from src.sim.actors.boards import (
    BOARD_KINDS, LOOPS, POWERED, build_board, build_board_rider, loop_length, pose_board_rider, random_board_rider,
    random_board_spec,
)
from src.sim.actors.people import BONES, random_person_spec


def _rider(kind, child=False, seed=3):
    spec = random_board_spec(seed, kind, child)
    person = random_person_spec(seed, "child" if spec.child else "adult", rider=True)
    return build_board_rider(build_board(spec), person)


def _joint(model, matrices, name):
    """Where a joint of the rider is, posed: its bone's matrix applied to its place at rest."""
    figure = model.rig["figure"]
    m = matrices[3 + BONES.index(name)]
    return m[:3, :3] @ figure.rig["joints"][name] + m[:3, 3]


@pytest.mark.parametrize("kind", BOARD_KINDS)
def test_every_board_is_built_on_its_wheels_and_a_childs_is_smaller(kind):
    adult = random_board_spec(1, kind, False)
    model = build_board(adult)
    assert model.triangles[:, 1].min() > -1e-3 and len(model.wheels) == (1 if kind == "onewheel" else 2)
    assert abs(model.triangles[:, 2].max() - model.triangles[:, 2].min() - adult.length) < 0.25
    if kind != "onewheel":
        child = random_board_spec(1, kind, True)
        assert child.child and child.deck_length < adult.deck_length and child.cruise < adult.cruise
        if adult.stem:
            assert child.stem < adult.stem


@pytest.mark.parametrize("kind", BOARD_KINDS)
def test_a_loop_turns_the_wheels_a_whole_number_of_times(kind):
    spec = random_board_spec(2, kind)
    for loop in ("kick", "ride"):
        turns = loop_length(spec, loop) / (2.0 * math.pi * spec.wheel_radius)
        assert abs(turns - round(turns)) < 1e-9 and turns >= 1


@pytest.mark.parametrize("kind", BOARD_KINDS)
def test_riding_both_feet_are_on_the_deck_and_stopped_one_is_on_the_ground(kind):
    model = _rider(kind)
    spec = model.spec
    ankle = model.rig["figure"].rig["ankle"]
    for phase in (0.0, 0.3, 0.7):
        pose = pose_board_rider(model, "ride", phase)
        for foot in ("foot_l", "foot_r"):
            assert abs(_joint(model, pose, foot)[1] - (spec.deck_top + ankle)) < 0.03
    stand = pose_board_rider(model, "stand")
    lows = sorted(_joint(model, stand, f)[1] for f in ("foot_l", "foot_r"))
    assert abs(lows[0] - ankle) < 0.03 and abs(lows[1] - (spec.deck_top + ankle)) < 0.03


@pytest.mark.parametrize("kind", ["kick_scooter", "skateboard"])
def test_a_push_puts_a_foot_on_the_ground_and_brings_it_back(kind):
    model = _rider(kind)
    ankle = model.rig["figure"].rig["ankle"]
    heights = [_joint(model, pose_board_rider(model, "kick", p), "foot_r")[1] for p in np.linspace(0.0, 1.0, 41)]
    assert min(heights) < ankle + 0.02                       # down on the ground, pushing
    assert abs(heights[0] - heights[-1]) < 1e-6              # and back where it began
    # Pushing, the foot goes back along the ground (it is what drives the board on).
    along = [_joint(model, pose_board_rider(model, "kick", p), "foot_r")[2] for p in (0.3, 0.55)]
    assert along[1] < along[0] - 0.25


@pytest.mark.parametrize("kind", BOARD_KINDS)
def test_the_loops_follow_on_from_each_other_without_a_jump(kind):
    model = _rider(kind)
    start_kick, start_ride = pose_board_rider(model, "kick", 0.0), pose_board_rider(model, "ride", 0.0)
    body = slice(3, None)                                    # (the wheels turn, of course)
    assert np.allclose(start_kick[body], pose_board_rider(model, "kick", 1.0)[body], atol=1e-6)
    assert np.allclose(start_ride[body], pose_board_rider(model, "ride", 1.0)[body], atol=1e-6)
    for name in ("pelvis", "head", "foot_l", "foot_r", "forearm_l", "forearm_r"):
        assert np.linalg.norm(_joint(model, start_kick, name) - _joint(model, start_ride, name)) < 0.05, name


@pytest.mark.parametrize("kind", ["kick_scooter", "e_scooter"])
def test_on_a_scooter_both_hands_hold_the_bar(kind):
    model = _rider(kind)
    pose = pose_board_rider(model, "ride", 0.2)
    figure = model.rig["figure"]
    reach = figure.rig["fore"] + 0.03 * figure.rig["height"]
    for tag in ("l", "r"):
        elbow = _joint(model, pose, f"forearm_{tag}")
        grip = model.anchors[f"grip_{tag}"]
        assert np.linalg.norm(grip - elbow) < reach + 0.03


def test_children_ride_scooters_and_skateboards_but_nobody_small_rides_a_one_wheel():
    kinds = {}
    for seed in range(300):
        spec, person = random_board_rider(seed)
        kinds.setdefault(spec.kind, []).append(spec.child)
        assert spec.child == (person.age == "child")
    assert set(kinds) == set(BOARD_KINDS)
    assert any(kinds["kick_scooter"]) and any(kinds["skateboard"]) and not any(kinds["onewheel"])
    assert set(POWERED) <= set(BOARD_KINDS) and set(LOOPS) == {"kick", "ride", "stand"}

"""Random controls and model behavior must never become imitation targets."""

import numpy as np
import pytest

from src.sim.control_api import DriverCommand
from training.playground import Lesson, completed_labels, disturb


def test_disturb_one_axis_and_respect_control_limits():
    command = DriverCommand(.98, .1, 0.)
    assert disturb(command, "brake") == DriverCommand(.98, 0., .35)
    assert disturb(DriverCommand(.98, 0., .2), "accelerate") == DriverCommand(.98, .65, 0.)
    assert disturb(command, "left") == DriverCommand(1., .1, 0.)
    assert disturb(command, "right").steer < command.steer
    assert command == DriverCommand(.98, .1, 0.)


def test_only_complete_finite_expert_intervals_supply_targets():
    labels = np.arange(36, dtype=float).reshape(12, 3)
    labels[6, 0] = np.nan
    events = [dict(tick=0, action="left"), dict(tick=2, takeover="drift", handback=4),
              dict(tick=5, takeover="drift", handback=7), dict(tick=8, takeover="standstill", handback=10),
              dict(tick=11, takeover="drift")]
    y = completed_labels(labels, events, dict(ended="time", crash=None, violations=[]))
    valid = [2, 3, 8, 9]
    np.testing.assert_array_equal(y[valid], labels[valid])
    assert np.isnan(np.delete(y, valid, axis=0)).all()


@pytest.mark.parametrize("failure", [dict(ended="off_terrain"), dict(crash={"kind": "car"}),
                                     dict(violations=["red_light"])])
def test_unsafe_lesson_discards_even_completed_recoveries(failure):
    report = dict(ended="time", crash=None, violations=[])
    y = completed_labels([(1., 2., 0.)], [dict(tick=0, takeover="drift", handback=1)], {**report, **failure})
    assert np.isnan(y).all()


def test_repeated_handbacks_need_sustained_alignment():
    lesson = Lesson(41, False)
    for tick in range(100):
        lesson.update(tick, speed=8., offset=float(tick in (3, 19, 55)), heading=0.)
    assert lesson.events == [dict(tick=3, takeover="drift", handback=29),
                             dict(tick=55, takeover="drift", handback=75)]


def test_seeded_errors_are_repeatable_and_yield_to_expert():
    def run(seed):
        lesson = Lesson(seed, True)
        for tick in range(1200):
            lesson.update(tick, speed=8., offset=0., heading=0.)
            if lesson.recovery is not None:
                assert lesson.action is None
        return lesson.events

    events = run(41)
    assert events == run(41) and events != run(42)
    assert {e["action"] for e in events if "action" in e} == {"left", "right", "accelerate", "brake"}
    lesson = Lesson(41, True)
    tick = lesson.next_action
    lesson.update(tick, 8., 0., 0.)
    assert lesson.action
    lesson.update(tick + 1, 8., 0., .3)
    assert lesson.action is None and lesson.recovery == tick + 1
    assert lesson.events[0]["duration"] == 1


def test_guard_takes_over_before_braking_and_waits_for_release():
    lesson = Lesson(5, True)
    lesson.update(0, 10., 0., 0., 50.)
    assert lesson.recovery is None
    lesson.update(1, 10., 0., 0., 35.)
    for tick in range(2, 80):
        lesson.update(tick, 0., 0., 0., 1.)
    assert lesson.recovery == 1 and not lesson.action
    lesson.update(80, 0., 0., 0.)
    assert lesson.events == [dict(tick=1, takeover="planned stop", handback=80)]

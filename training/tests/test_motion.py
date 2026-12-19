from types import SimpleNamespace

import numpy as np

from training import pid_plan
from training.one_road import Assisted
from training.pid_driver import LaneDriver


def test_expert_pose_only_changes_pose(monkeypatch):
    driver = Assisted.__new__(Assisted)
    driver.mode = "expert-pose"
    driver.teacher = SimpleNamespace(target=SimpleNamespace(road_lateral_error=1., road_heading_error=-.2))
    monkeypatch.setattr(LaneDriver, "accept", lambda self, outputs: outputs)
    plan = np.ones((1, pid_plan.SIZE), dtype="f")
    memory = np.ones((1, 256))
    result, state = driver.accept((plan, memory))
    np.testing.assert_array_equal(result[0, :2], [1., -2.])
    np.testing.assert_array_equal(result[:, 2:], plan[:, 2:])
    assert state is memory and plan[0, 1] == 1.


def test_only_complete_successful_returns_are_accepted():
    from training.motion_data import accepted

    report = dict(ended="time", violations=[], crash=None)
    trace = [(3., 0., 8.)] * 70 + [(0., 0., 8.)] * 10
    assert accepted(report, trace)
    assert not accepted(report, trace[1:])
    assert not accepted(report, trace[::-1])
    assert not accepted(dict(report, crash={"kind": "wall"}), trace)
    assert not accepted(dict(report, violations=["red"]), trace)
    assert not accepted(report, trace + trace)

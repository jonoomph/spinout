from types import SimpleNamespace

import numpy as np

from training import pid_plan
from training.signal_check import center_label


def test_lane_label_ignores_recovery_merge(monkeypatch):
    plan = np.zeros(pid_plan.SIZE, dtype="f")
    plan[3::4] = -1.
    monkeypatch.setattr(pid_plan, "label", lambda t, p: plan.copy())
    target = SimpleNamespace(road_lateral_error=-2., road_heading_error=.1)
    planner = SimpleNamespace(_last_projection=(2.,), s=[0., 57.],
                              _curvatures_at=lambda s: np.full_like(s, .01))
    out = center_label(SimpleNamespace(target=target), planner)
    np.testing.assert_allclose(out[:2], [-2., 1.])
    np.testing.assert_allclose(out[3::4][:28], .5)
    assert np.isnan(out[3::4][28:]).all()

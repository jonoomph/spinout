from types import SimpleNamespace

import numpy as np
import pytest

from training import pid_plan
from training.signal_check import center_label
from training.visual_probe import POSES, geometry, metrics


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


def test_paired_camera_response_cancels_bias():
    truth = np.zeros((len(POSES), 6))
    truth[:, [0, 5]] = POSES
    report = metrics(truth + .5, truth)
    assert report["response"] == [1., 1., 1.]
    assert report["mae"] == [.5] * 6
    assert metrics(truth * 0, truth)["response"] == [0., 0., 0.]


def test_position_loss_matches_viewer():
    torch = pytest.importorskip("torch")
    from training.near_field import integrated, objective

    plan = np.random.default_rng(7).normal(size=(2, pid_plan.SIZE)).astype("f")
    lateral = torch.tensor(np.column_stack((plan[:, :2], plan[:, 3::4])), requires_grad=True)
    y = integrated(lateral)
    for i, row in enumerate(plan):
        state = SimpleNamespace(v_ego=8.)
        expected = pid_plan.path(pid_plan.decode(state, row, distance_plan=True), row)
        np.testing.assert_allclose(y[i].detach().numpy(), expected[1:, 1], atol=1e-5)
    np.testing.assert_allclose(geometry(plan)[:, 2:5], y.detach().numpy()[:, [4, 9, 14]], atol=1e-5)
    objective(lateral, torch.zeros_like(lateral), True).backward()
    assert torch.isfinite(lateral.grad).all() and lateral.grad.abs().sum() > 0


def test_near_field_has_no_access_to_teacher_or_history():
    torch = pytest.importorskip("torch")
    from training.near_field import Near

    model = Near("ground-contrast-spatial").eval()
    wide = torch.zeros((2, 192, 512, 3), dtype=torch.uint8)
    assert model.pixels(wide).shape == (2, 3, 64, 128)
    pred = model(wide)
    assert pred.shape == (2, 2)
    torch.testing.assert_close(pred[0], pred[1])


def test_fixed_budget_keeps_paired_views_and_labels():
    pytest.importorskip("torch")
    from training.near_field import alternate_moments
    from training.visual_probe import EXTRA

    count = len(POSES) + len(EXTRA)
    labels = np.arange(20 * count)
    images = labels[:, None, None, None]
    kept = alternate_moments(labels)
    assert len(kept) == 10 * count
    np.testing.assert_array_equal(kept, alternate_moments(images).ravel())
    np.testing.assert_array_equal(kept.reshape(10, count), labels.reshape(20, count)[1::2])
    with pytest.raises(ValueError):
        alternate_moments(labels[:-1])

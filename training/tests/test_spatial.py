"""Camera-only lateral feedback and the existing joint policy share one export."""

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from training.spatial_export import Feedback, correction
from training.spatial_fit import RoadGeometry


def test_feedback_has_correct_sign_and_damping():
    state = torch.tensor([[1., 0.], [-1., 0.], [1., -.1], [4., .3], [0., 0.]])
    result = correction(state, torch.full((5,), 6.))
    assert result[0] > 0 and result[1] == -result[0]
    assert 0 < result[2] < result[0]  # already heading back
    assert result[3] == 4 and result[4] == 0


def test_feedback_preserves_pedals_memory_and_plan():
    class Driver(nn.Module):
        def forward(self, road, wide, scalars, memory):
            return torch.ones(1, 5), memory, scalars, road

    policy = Feedback(Driver(), nn.Identity())
    state = torch.tensor([[1., 0., 0., 0., 0.]])
    plan, sensors, memory = torch.rand(1, 13, 13), torch.rand(1, 12), torch.rand(1, 256)
    action, after, features, prediction, geometry = policy(plan, state, sensors, memory)
    assert action[0, 0] > 1
    assert (action[0, 1:] == 1).all()
    assert after is memory and features is sensors and prediction is plan and geometry is state


@pytest.mark.parametrize("spatial", [False, True])
def test_visual_readout_accepts_game_camera(spatial):
    model = RoadGeometry(spatial).eval()
    state = model(torch.zeros(1, 192, 512, 3, dtype=torch.uint8))
    assert state.shape == (1, 5) and torch.isfinite(state).all()


def test_heading_only_ignores_arbitrary_offset():
    states = torch.tensor([[2., .1], [-2., .1], [1., 0.]])
    result = correction(states, torch.full((3,), 8.), heading_only=True)
    assert result[0] == result[1] and result[0] > 0
    assert result[2] == 0

"""Score route progress and centering together on disjoint roads."""
import pytest

from training.road_scale import RESERVED, TRAIN, compare


def test_split_is_disjoint():
    assert len(set(TRAIN)) == len(set(RESERVED)) == 10
    assert set(TRAIN).isdisjoint(RESERVED)


def test_road_comparison_rejects_stalls_and_geometry_changes():
    ref = dict(seed=1, change="normal", geometry="road1", ended="time", metres=500.,
               stationary_end_s=0, violations=[], worst_off=.1)
    assert compare(ref, ref)["passed"]
    for update in (dict(metres=399), dict(stationary_end_s=10), dict(ended="crash"),
                   dict(worst_off=1.3), dict(violations=["stop_sign"])):
        assert not compare({**ref, **update}, ref)["passed"]
    with pytest.raises(ValueError):
        compare({**ref, "geometry": "other"}, ref)


def test_intermediate_export_keeps_original_weights():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from training.pid_fit import SaveIntermediate

    layer = torch.nn.Linear(1, 1)
    callback = SaveIntermediate(2)
    callback.on_train_batch_end(SimpleNamespace(global_step=1), layer, None, None, 0)
    assert callback.weights is None
    callback.on_train_batch_end(SimpleNamespace(global_step=2), layer, None, None, 0)
    with torch.no_grad():
        layer.weight.add_(1.)
    assert not torch.equal(layer.weight, callback.weights["weight"])


def test_probe_matches_controller_preview():
    import numpy as np
    from src.sim.control_api import VehicleState
    from training import pid_plan
    from training.road_probe import forecast

    outputs = np.random.default_rng(3).normal(0, .1, (4, pid_plan.SIZE)).astype("f")
    state = VehicleState(v_ego=10.)
    for plan, result in zip(outputs, forecast(outputs)):
        t = pid_plan.decode(state, plan, distance_plan=True)
        expected = pid_plan.path(t, plan)[[5, 10, 15], 1]
        np.testing.assert_allclose(result[:3], expected, atol=1e-6)
        assert result[3] == pytest.approx(t.future.speed[10] - state.v_ego)

"""The model takes what the sim gives and its ONNX file gives the same answers.  Runs only in training/.venv."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")

from training.model import OUTPUTS, DrivingModel, export, laplace, loss  # noqa: E402
from training.sim import SCALARS, SIZE, curvature_of, lateral_accel  # noqa: E402


def _batch(n=3, seed=0):
    rng = np.random.default_rng(seed)
    width, height = SIZE
    pictures = [rng.integers(0, 256, (n, height, width, 3), dtype=np.uint8) for _ in range(2)]
    return (*pictures, rng.normal(size=(n, len(SCALARS))).astype(np.float32))


def test_the_model_takes_the_sims_pictures_and_gives_its_outputs():
    out = DrivingModel(pretrained=False)(*(torch.from_numpy(x) for x in _batch()))
    assert out.shape == (3, len(OUTPUTS))


def test_the_onnx_file_gives_what_the_model_gives(tmp_path):
    model = DrivingModel(pretrained=False).eval()
    path = tmp_path / "m.onnx"
    export(model, str(path))
    road, wide, scalars = _batch(2, seed=1)
    got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(
        None, {"road": road, "wide": wide, "scalars": scalars})[0]
    with torch.no_grad():
        want = model(*(torch.from_numpy(x) for x in (road, wide, scalars))).numpy()
    assert np.abs(got - want).max() < 1e-4


def test_missing_labels_are_left_out_of_the_loss():
    mu, log_b = torch.zeros(4), torch.zeros(4)
    y = torch.tensor([1.0, float("nan"), -1.0, float("nan")])
    assert laplace(mu, log_b, y).item() == pytest.approx(1.0)
    out = torch.zeros(2, len(OUTPUTS))
    parts = loss(out, torch.tensor([float("nan")] * 2), torch.tensor([0.0, 0.0]), torch.tensor([False, True]))
    assert math.isfinite(parts["total"].item()) and parts["steer"].item() == 0.0


def test_steering_as_lateral_acceleration_turns_back_into_the_same_curvature():
    for curvature, speed in ((0.01, 20.0), (-0.05, 1.0), (0.0, 0.0)):
        assert curvature_of(lateral_accel(curvature, speed), speed) == pytest.approx(curvature)


def test_record_only_fresh_commands():
    from types import SimpleNamespace
    from training.sim import _drive

    class Env:
        _controller_last_command = SimpleNamespace(throttle=0.1, brake=0.0)
        _telemetry = SimpleNamespace(state=SimpleNamespace(v_ego=0.0))
        dt = 1 / 60
        violations = []
        time = episode_cost = 0.0
        world = SimpleNamespace(route=SimpleNamespace(maneuvers=[]))
        _planner = SimpleNamespace(_last_projection=None, stops=[], speed=SimpleNamespace(stops=[
            SimpleNamespace(kind="stop_sign", cleared=True), SimpleNamespace(kind="signal", cleared=True),
            SimpleNamespace(kind="stop_sign", cleared=False)]))
        _controller_following_last_step = True
        tick = 0

        def step(self, *_):
            self.tick += 1
            self.time = self.tick / 60
            self._controller_timer = ((self.tick - 1) % 6) / 60
            return None, None, False, False, {}

    env = Env()
    ticks = []
    report = _drive(env, 0.3, lambda: ticks.append(env.tick))
    assert report["signs_passed"] == 1
    assert report["stationary_end_s"] == report["longest_stationary_s"] == 0.3
    assert report["throttle_ticks"] == 3 and report["brake_ticks"] == 0
    assert ticks == [1, 7, 13]


def test_stop_errors_even_when_accuracy_is_high():
    from training.memorize import fit_report

    data = dict(steer=np.zeros(100), accel=np.zeros(100), stop=np.arange(100) == 0)
    report = fit_report(np.zeros((100, 5)), data)
    assert report["stop_accuracy"] == 0.99
    assert report["missed_stops"] == report["stop_examples"] == 1
    assert report["false_stops"] == 0


@pytest.mark.parametrize("lstm", [False, True])
def test_recurrent_export_streams_like_training(tmp_path, lstm):
    model = DrivingModel(pretrained=False, memory=32, feedback=True, lstm=lstm).eval()
    path = tmp_path / "memory.onnx"
    export(model, str(path))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    road, wide, scalars = _batch(4)
    scalars = np.pad(scalars, ((0, 0), (0, 2)))
    with torch.no_grad():
        expected, final = model(*(torch.from_numpy(x) for x in (road, wide, scalars)), steps=2)
    for drive in range(2):
        state = np.zeros((1, model.memory_size), dtype=np.float32)
        for i in range(2 * drive, 2 * drive + 2):
            result, state = session.run(None, {"road": road[i:i+1], "wide": wide[i:i+1],
                                               "scalars": scalars[i:i+1], "memory": state})
            np.testing.assert_allclose(result[0], expected[i].numpy(), atol=1e-4)
        np.testing.assert_allclose(state[0], final[drive].numpy(), atol=1e-4)


def test_comparison_never_splices_drives_in_a_window():
    from training.compare import examples

    drives = [dict(steer=np.arange(n), scalars=np.zeros((n, len(SCALARS) + 2))) for n in (5, 3)]
    data = examples(drives, steps=2, feedback=False)
    assert data["steer"].tolist() == [0, 1, 2, 3, 0, 1]
    assert data["scalars"].shape == (6, len(SCALARS))


def test_recovery_comparison_equalizes_training_updates():
    from training.compare import matched_data

    original = {"steer": np.arange(5)}
    for n in (0, 2, 4):
        result = matched_data(original, [{"steer": np.full(n, -1)}], total=4, seed=41)
        assert len(result["steer"]) == 9
        assert (result["steer"] == -1).sum() == n


def test_expert_takeover_holds_the_speed_plan(monkeypatch):
    from types import SimpleNamespace
    from training.sim import model_controller

    scalars = SimpleNamespace(name="scalars", shape=[1, len(SCALARS)])
    session = SimpleNamespace(get_outputs=lambda: [], get_inputs=lambda: [scalars])
    monkeypatch.setattr(ort, "InferenceSession", lambda *args, **kwargs: session)
    driver = model_controller("unused")
    assert not driver.controls_speed
    driver.expert = True
    assert driver.controls_speed
    driver.expert = False
    assert not driver.controls_speed
    assert model_controller("unused", "steer").controls_speed


def test_speed_targets_do_not_cross_the_end_of_a_drive():
    from training.compare import speed_targets

    drives = [{"steer": np.zeros(n), "scalars": np.arange(n)[:, None] / 30.0} for n in (12, 3, 11)]
    targets = speed_targets(drives)
    np.testing.assert_allclose(targets[[0, 1, 15]], [1.0, 1.1, 1.0])
    assert np.isfinite(targets).sum() == 3


def test_speed_controller_converts_to_bounded_acceleration():
    from training.model import SpeedController

    class Predictor(torch.nn.Module):
        scalar_count = len(SCALARS)

        def forward(self, road, wide, scalars):
            return torch.tensor([[0.5, -1., 1., 0., -2.] for _ in scalars])

    scalars = torch.zeros(3, len(SCALARS))
    scalars[:, 0] = torch.tensor([0., 9., 20.]) / 30
    out = SpeedController(Predictor())(None, None, scalars)
    np.testing.assert_allclose(out[:, 2], [2., 1., -4.])
    np.testing.assert_allclose(out[:, 3], math.log(10.))
    assert (out[:, 0] == 0.5).all() and (out[:, 4] == -2.).all()


def test_turn_report_checks_the_stop_line_and_turn_exit():
    from types import SimpleNamespace
    from training.sim import turn_report

    maneuvers = [{"kind": "left", "s": 50, "end_s": 70}, {"kind": "right", "s": 100, "end_s": 115}]
    stops = [SimpleNamespace(s=45, kind="signal", state_fn=lambda t: "red" if t < 2 else "green"),
             SimpleNamespace(s=95, kind="stop_sign", state_fn=None)]
    trace = [(0, 30, 0, 6), (1, 44, 0.1, 0), (2, 50, 0.4, 3), (3, 74, 0.2, 5), (4, 95, 0.2, 1)]
    left, right = turn_report(maneuvers, stops, trace)
    assert left["red_on_approach"] and left["min_speed_mps"] == 0
    assert left["reached_exit"] and left["worst_off"] == 0.4
    assert not right["reached_exit"] and right["control"] == "stop_sign"

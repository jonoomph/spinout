"""Episode boundaries, recurrent state and rewind checks."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")

from training.episode import DrivingModel, Policy, batch_episodes, export_stream, imitation
from training.practice import passed, rewind
from training.sim import SCALARS, SIZE


def test_unlabelled_prefix_supplies_memory_without_training_on_model_commands():
    rng = np.random.default_rng(41)
    length = 65
    x = rng.normal(size=(length, 2 * DrivingModel.FEATURES + len(SCALARS))).astype("f")
    y = np.zeros((length, 3), dtype="f")
    y[:20] = np.nan
    features, labels = batch_episodes([dict(x=x, y=y), dict(x=x[:30], y=y[:30])])
    features.requires_grad_()
    out, _ = Policy(8)(features)
    out.retain_grad()
    loss = imitation(out, labels)
    loss.backward()
    assert torch.isfinite(loss)
    assert not out.grad[:, :20].any() and not out.grad[1, 30:].any()
    assert features.grad[0, 19].abs().sum() > 0


def test_export_steps_match_full_episode_and_cached_features(tmp_path):
    torch.manual_seed(41)
    encoder, policy = DrivingModel(pretrained=False).eval(), Policy(16).eval()
    path = tmp_path / "stream.onnx"
    export_stream(path, encoder, policy)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(41)
    state = np.zeros((1, 32), dtype="f")
    predictions, features = [], []
    for _ in range(3):
        image = rng.integers(0, 256, (1, SIZE[1], SIZE[0], 3), dtype=np.uint8)
        data = dict(road=image, wide=image, scalars=rng.normal(size=(1, len(SCALARS))).astype("f"), memory=state)
        out, state, cached = session.run(None, data)
        predictions.append(out[0, [0, 2, 4]])
        features.append(cached[0])
    with torch.no_grad():
        expected, (h, c) = policy(torch.tensor(np.stack(features))[None])
    np.testing.assert_allclose(predictions, expected[0].numpy(), atol=1e-5)
    np.testing.assert_allclose(state, torch.cat((h[0], c[0]), 1).numpy(), atol=1e-5)


def test_checkpoint_is_before_the_failure_and_never_uses_future_controls():
    run = dict(report=dict(trigger_s=7.52, seconds=40), commands=list(range(400)),
               poses=list(range(400)), trim=list(range(400)))
    prefix = rewind(run, 4)
    assert prefix["commands"] == list(range(35))
    assert prefix["pose"] == prefix["trim"] == 35
    assert not rewind(run, 9)["commands"]


def test_progress_cannot_hide_a_missed_turn_or_traffic_violation():
    reference = dict(ended="time", violations=[], worst_off=.2, metres=120., signs_passed=1,
                     stationary_end_s=0., turns=[dict(direction="left", reached_exit=True)])
    assert passed(reference, reference)
    for change in [dict(turns=[]), dict(violations=["red_light"]), dict(metres=60),
                   dict(worst_off=3.), dict(stationary_end_s=10.), dict(signs_passed=0)]:
        assert not passed({**reference, **change}, reference)


def test_pool_keeps_optional_arguments_when_mixing_branches_and_fresh_drives():
    from training.sim import run_many

    assert run_many(pow, [(3, 2, 5), (3, 2)], workers=2) == [4, 9]


def test_scenes_are_reproducible_and_disjoint_from_practice():
    from training.practice import extra_scenes, SCENES

    scenes = extra_scenes(15, 43)
    assert scenes == extra_scenes(15, 43)
    assert len({scene[0] for scene in scenes}) == 15
    assert not ({scene[0] for scene in scenes} & {s for s, _ in SCENES})


def test_first_turn_progress_is_visible_even_after_a_later_crash():
    from training.practice import metrics

    ref = dict(ended="time", seconds=40., violations=[], worst_off=.2, metres=100., signs_passed=1,
               stationary_end_s=0., turns=[dict(direction="left", reached_exit=True, worst_off=.6)])
    result = metrics([{**ref, "ended": "crash", "worst_off": 3., "trigger_s": 15.}], [ref])
    assert result["median_before_trigger_s"] == 15.
    assert result["passed"] == 0 and result["first_turns_on_route"] == 1


def test_live_driver_holds_commands_and_discards_late_results(monkeypatch):
    from concurrent.futures import Future
    from types import SimpleNamespace

    from training.sim import model_controller

    session = SimpleNamespace(get_outputs=lambda: [], get_inputs=lambda: [SimpleNamespace(name="scalars", shape=[1, len(SCALARS)]),
                                                  SimpleNamespace(name="memory", shape=[1, 4])], run=None)
    monkeypatch.setattr(ort, "InferenceSession", lambda *args, **kwargs: session)
    driver = model_controller("test.onnx", interactive=True)
    driver.reset()
    driver._env = SimpleNamespace(time=0.)
    jobs = []

    def submit(*args):
        job = Future()
        job.set_running_or_notify_cancel()
        jobs.append(job)
        return job

    driver.worker = SimpleNamespace(submit=submit)
    driver.capture = lambda: (None, {"memory": driver.memory})
    driver.controls = lambda frame, out, telemetry, manual: out[0]
    for i in range(6):
        driver._env.time = i / 60
        if i == 2:
            jobs[0].set_result([np.array([[.4]]), np.ones((1, 4))])
        command = driver.step(None, None)
        assert (command.steer == 0 if i < 2 else command == .4)
    assert len(jobs) == 1
    driver._env.time = .1
    assert driver.step(None, None) == .4
    assert len(jobs) == 2
    driver._env.time = .3
    assert driver.step(None, None) == .4
    assert len(jobs) == 2
    driver.reset()
    jobs[1].set_result([np.array([[.9]]), np.ones((1, 4))])
    assert driver.step(None, None).steer == 0
    assert not driver.memory.any()

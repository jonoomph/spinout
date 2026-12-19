import json
from types import SimpleNamespace

import pytest

from training import pid_plan
from training.speed_roads import cases, score, traffic
from training.speed_run import baseline


def test_checkpoint_layouts(tmp_path):
    source = tmp_path / "hour-01"
    source.mkdir()
    (source / "best.json").write_text(json.dumps({"checkpoint": 15}))
    file = tmp_path / "signals/perception-hour-01-015.onnx"
    file.parent.mkdir()
    file.touch()
    assert baseline(source) == (15, tmp_path, file)
    fresh = source / "ten-roads/distance.pt"
    fresh.parent.mkdir()
    fresh.touch()
    with pytest.raises(FileNotFoundError):
        baseline(source)
    export = source / "signals/perception-best.onnx"
    export.parent.mkdir()
    export.touch()
    assert baseline(source) == (15, source, export)


def test_controls_require_known_and_uncleared():
    light = SimpleNamespace(kind="signal", cleared=False, s=30, known=False, shows=lambda time: "red")
    planner = SimpleNamespace(stops=[light], _last_projection=(10., 0., 0.))
    assert traffic(planner, 0.) == (0, 80.)
    light.known = True
    assert traffic(planner, 0.) == (2, 20.)
    light.cleared = True
    assert traffic(planner, 0.) == (0, 80.)


def test_drives_require_matching_geometry_and_progress():
    roads = list(cases(16, 4))
    assert len({seed for _, seed in roads}) == 40
    assert roads[-8] == ("country", 61500)
    ref = dict(template="town", seed=1, geometry="a", origin=15., metres=215., accepted=True)
    sign = dict(kind="stop_sign", stopped=True, crossed=False, red_stop=False)
    drive = dict(**ref, events=[sign], ended="time", stationary_end_s=10.,
                 violations=[], worst_off=.1, crash=None)
    report = score([drive], [ref])["town"]
    assert report["signs_stopped"] == 1 and report["signs_resumed"] == 0 and report["passed"] == 0
    drive["stationary_end_s"] = 0.
    sign["crossed"] = True
    assert score([drive], [ref])["town"]["passed"] == 1
    drive["metres"] = 165.
    assert score([drive], [ref])["town"]["passed"] == 0
    drive["geometry"] = "b"
    with pytest.raises(ValueError):
        score([drive], [ref])


@pytest.mark.parametrize("visual", [True, False])
def test_whole_drive_matches_stepwise_and_preserves_lane(visual):
    torch = pytest.importorskip("torch")
    from training.speed import Speed, combine, inputs

    state = torch.rand(8, 3)
    original = torch.randn(8, pid_plan.SIZE)
    x = inputs(torch.randn(8, 32), state, original)
    model = Speed(x.size(1), visual).eval()
    full = model(x[None], state[None])
    plan = combine(original[None], full)[0]
    memory = None
    for i in range(8):
        step = model(x[None, i:i+1], state[None, i:i+1], memory)
        memory = step[-1]
        torch.testing.assert_close(combine(original[None, i:i+1], step)[0, 0], plan[i])
    for col in (slice(2), slice(3, None, 4), slice(6, None, 4)):
        assert torch.equal(plan[:, col], original[:, col])
    if visual:
        x[:, -Speed.extra:] += 1
        changed = model(x[None], state[None])
        for idx in (3, 4):
            torch.testing.assert_close(changed[idx], full[idx])


def test_speed_bias_preserves_absolute_reference_and_padding_is_ignored():
    torch = pytest.importorskip("torch")
    from training.speed import Speed, inputs, jitter, loss

    state = torch.rand(6, 3)
    plan = torch.randn(6, pid_plan.SIZE)
    x = inputs(torch.randn(6, 32), state, plan)[None]
    biased, shifted, delta = jitter(x, state[None])
    torch.testing.assert_close(shifted[..., :1], state[None, :, :1] + delta / 30)

    def absolute(t):
        return 10 * t[..., -Speed.extra] + 5 * t[..., -2]
    torch.testing.assert_close(absolute(x), absolute(biased))
    model = Speed(x.size(-1)).eval()
    pred = model(x, state[None])
    valid = torch.tensor([[True] * 4 + [False] * 2])
    controls = torch.zeros(1, 6, 2)
    before = loss(pred, plan[None], controls, valid)
    plan[4:] += 20
    torch.testing.assert_close(before, loss(pred, plan[None], controls, valid))

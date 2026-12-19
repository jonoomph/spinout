"""The student only sees cameras and vehicle sensors. Both PIDs follow its one plan."""
from types import SimpleNamespace

import numpy as np
import pytest

from src.sim.control_api import DriverCommand, FuturePreview, PlannerTarget, TelemetrySnapshot, VehicleState
from training import pid_plan
from training.pid_driver import LaneDriver, Tracker


def snapshot(curve=.02):
    return TelemetrySnapshot(
        VehicleState(v_ego=10.),
        PlannerTarget(lateral_error=.3, heading_error=-.05, stop_distance=12.),
        FuturePreview(curvature=(curve,) * 50, speed=(11.,) * 50, long_accel=(.75,) * 50,
                      roll_lataccel=(.1,) * 50, dt=.1))


def test_pid_plan_round_trip():
    t = snapshot()
    out = pid_plan.decode(t.state, pid_plan.label(t))
    assert out.target.lateral_error == pytest.approx(.3)
    assert out.target.heading_error == pytest.approx(-.05)
    assert out.target.stop_distance == pytest.approx(12.)
    assert out.target.speed == pytest.approx(11.)
    assert out.target.long_accel == pytest.approx(.75)
    assert out.target.lat_accel == pytest.approx(121 * .02)
    assert out.future.distance[-1] == pytest.approx(33.)
    assert out.future.roll_lataccel[-1] == pytest.approx(.1)
    t.target.stop_distance = np.inf
    assert np.isinf(pid_plan.decode(t.state, pid_plan.label(t)).target.stop_distance)


def test_blue_curve_and_pid_steer_same_way():
    for curvature in (.02, -.02):
        t = snapshot(curvature)
        t.target = PlannerTarget()
        controller = Tracker()
        controller.attach(SimpleNamespace(car=None))
        controller.enable()
        controller.current = pid_plan.decode(t.state, pid_plan.label(t))
        command = controller.follow(t.state, DriverCommand())
        assert command.steer * curvature > 0
        assert pid_plan.path(controller.current)[-1, 1] * curvature < 0


@pytest.mark.parametrize("width", [256, 272])
def test_student_does_not_read_expert_and_resets(monkeypatch, width):
    import onnxruntime as ort
    calls = []

    def infer(names, inputs):
        assert set(inputs) == {"road", "wide", "memory", "scalars"}
        assert inputs["scalars"].shape == (1, 3)
        calls.append(inputs)
        return pid_plan.label(snapshot())[None], np.ones_like(inputs["memory"])

    session = SimpleNamespace(run=infer, get_outputs=lambda: [SimpleNamespace(name="pid_plan")],
                              get_inputs=lambda: [SimpleNamespace(name="memory", shape=[1, width])])
    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **kw: session)
    driver = LaneDriver("dummy")
    env = SimpleNamespace(car=None, time=0.)
    driver._env, driver.dt = env, 1 / 60
    driver.views = lambda: (np.zeros(1), np.zeros(1))
    driver.enable()
    # Missing target and future would immediately expose any dependence on the expert.
    telemetry = SimpleNamespace(state=VehicleState(v_ego=10.))
    for i in range(12):
        env.time = i / 60
        driver.step(telemetry, DriverCommand())
    assert len(calls) == 2
    assert calls[0]["memory"].shape == (1, width)
    assert not calls[0]["memory"].any() and calls[1]["memory"].all()
    env.time = .2
    driver.observe_override(telemetry.state)
    assert len(calls) == 3 and calls[-1]["memory"].all()
    active = driver.current
    driver.resume_from_override()
    assert driver.memory.all() and driver.current is active
    driver.reset()
    assert not driver.memory.any() and driver.current is None


def test_distance_plan_is_visible_at_rest_and_reaches_controller_in_motion():
    plan = np.zeros(pid_plan.SIZE, dtype='f')
    plan[2] = 1
    plan[3::4] = np.linspace(0, 1, pid_plan.N)
    stopped = pid_plan.decode(VehicleState(), plan, distance_plan=True)
    moving = pid_plan.decode(VehicleState(v_ego=10.), plan, distance_plan=True)
    assert stopped.future.distance[-1] == 0
    assert moving.future.distance[-1] == pytest.approx(30.)
    assert moving.future.curvature[10] == pytest.approx(.02 / 6)
    line = pid_plan.path(stopped, plan)
    np.testing.assert_allclose(line[:, :2], pid_plan.path(moving, plan)[:, :2])
    assert np.linalg.norm(np.diff(line[:, :2], axis=0), axis=1).sum() == pytest.approx(60.)
    assert line[-1, 1] < 0


def test_distance_teacher_uses_road_ahead_when_car_is_stationary():
    t = snapshot()
    t.future.speed = (0.,) * 50
    planner = SimpleNamespace(_last_projection=(5., 0., 0.), s=[0., 55.],
                              _curvatures_at=lambda s: .001 * (s - 5.),
                              merge_at=lambda s: (0., 0., .002))
    target = pid_plan.label(t, planner)
    assert target[3] == pytest.approx(.1)
    assert target[3 + 10 * 4] == pytest.approx(1.1)
    assert np.isnan(target[3::4][-1])

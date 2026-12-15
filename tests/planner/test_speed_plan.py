"""Speed planning: comfortable profiles, stops and signals."""

import math

import numpy as np
import pytest

from src.sim.speed_plan import (
    ComfortLimits,
    SpeedPlanner,
    StopPoint,
    curve_speed_cap,
    solve_profile,
)


def _route(length=800.0, cruise=20.0):
    s = np.arange(0.0, length + 1.0, 1.0)
    return s, np.full(len(s), cruise)


def _jerk(profile):
    return np.gradient(profile.a, profile.t)[2:]


def test_curve_cap_is_the_comfortable_cornering_speed():
    cap = curve_speed_cap(np.array([0.0, 1.0 / 50.0, -1.0 / 200.0]), lat_accel=2.0, v_max=40.0)
    assert cap[0] == pytest.approx(40.0)
    assert cap[1] == pytest.approx(math.sqrt(2.0 * 50.0))
    assert cap[2] == pytest.approx(math.sqrt(2.0 * 200.0))


def test_profile_stays_under_cap_and_within_comfort_limits():
    s, cap = _route()
    cap[300:340] = 8.0  # a slow bend
    limits = ComfortLimits()
    profile = solve_profile(s, cap, v0=0.0, limits=limits)

    assert np.all(profile.v <= np.interp(profile.s, s, cap) + 1e-6)
    assert profile.a.max() <= limits.accel + 0.02
    assert profile.a.min() >= -limits.decel - 0.02
    # Jerk is limited; a peak straight into braking may use both ramps at once.
    assert np.abs(_jerk(profile)).max() <= (limits.accel + limits.decel) / (
        max(limits.accel, limits.decel) / limits.jerk
    ) + 0.05
    assert profile.speed_at(320.0) == pytest.approx(8.0, abs=0.05)
    assert profile.speed_at(600.0) == pytest.approx(20.0, abs=0.05)


@pytest.mark.parametrize("v0,a0", [(0.0, 0.0), (20.0, 0.0), (12.0, 1.0), (12.0, -1.0)])
def test_profile_starts_from_the_cars_own_state(v0, a0):
    s, cap = _route()
    profile = solve_profile(s, cap, v0=v0, a0=a0)
    assert profile.s[0] == pytest.approx(0.0)
    assert profile.v[0] == pytest.approx(v0, abs=1e-6)
    assert profile.a[0] == pytest.approx(a0, abs=1e-6)
    assert profile.a[1] == pytest.approx(a0, abs=0.08)
    assert np.all(np.diff(profile.s) >= -1e-9)


def test_profile_stops_exactly_and_lands_softly():
    s, cap = _route()
    stop = StopPoint(s=500.0, dwell=2.0)
    profile = solve_profile(s, cap, v0=20.0, stops=[stop])

    still = np.where(profile.v == 0.0)[0]
    assert still.size
    assert profile.s[still[0]] == pytest.approx(500.0, abs=1e-3)
    # It stands for the dwell, then moves on.
    assert profile.t[still[-1]] - profile.t[still[0]] >= 2.0
    assert profile.s[-1] > 520.0
    # The last moment before standing still is gentle: braking has eased off.
    just_before = still[0] - 4
    assert abs(profile.a[just_before]) < 0.5
    assert profile.speed_at(499.0) < 2.0


def test_too_fast_for_a_stop_brakes_just_hard_enough():
    s, cap = _route(length=300.0)
    limits = ComfortLimits()
    # 20 m/s with 100 m to go needs about 2.5 m/s^2, more than is comfortable.
    profile = solve_profile(s, cap, v0=20.0, stops=[StopPoint(s=100.0)], limits=limits)
    assert profile.a.min() < -limits.decel - 0.3
    assert profile.a.min() > -4.5
    still = np.where(profile.v == 0.0)[0]
    assert profile.s[still[0]] == pytest.approx(100.0, abs=0.5)


def _drive(planner, seconds, *, s0=0.0, v0=0.0, dt=0.05, follow=True, start_time=0.0):
    """Move a point along the plan exactly as planned; returns (t, s, v) rows."""
    s_now, v_now, time = s0, v0, start_time
    rows = []
    for _ in range(int(seconds / dt)):
        planner.update(s_now, v_now, 0.0, time, following=follow)
        v_plan, a_plan = planner.target(s_now)
        if v_plan < 0.05 and v_now < 0.05:
            # Standing: look a moment ahead in the plan, as a controller does.
            ahead = planner.profile.sample_time(
                planner.profile.time_at(planner.plan_station(s_now)) + 0.5
            )
            v_now = 0.2 if float(ahead[1]) > 0.02 else 0.0
        else:
            v_now = max(v_plan, 0.0)
        s_now += v_now * dt
        time += dt
        rows.append((time, s_now, v_now))
    return np.array(rows)


def test_planner_waits_at_a_stop_sign_then_goes():
    s, cap = _route(length=600.0, cruise=15.0)
    planner = SpeedPlanner()
    stop = StopPoint(s=200.0, dwell=1.5)
    planner.set_route(s, cap, [stop])

    rows = _drive(planner, 60.0)
    stopped = rows[(rows[:, 2] < 0.05) & (rows[:, 0] > 5.0)]
    assert stopped.size
    assert np.all(np.abs(stopped[:, 1] - 200.0) < 1.0)
    assert stopped[-1, 0] - stopped[0, 0] >= 1.4
    assert stop.cleared and not stop.ran
    assert rows[-1, 1] > 300.0
    assert planner.status.stop_distance == math.inf


def test_planner_reports_the_stop_it_is_braking_for():
    s, cap = _route(length=600.0, cruise=15.0)
    planner = SpeedPlanner()
    planner.set_route(s, cap, [StopPoint(s=200.0)])
    planner.update(150.0, 15.0, 0.0, 0.0, following=True)
    assert planner.status.stop_kind == "stop_sign"
    assert planner.status.stop_distance == pytest.approx(50.0)
    assert planner.status.phase == "braking"


def test_driving_past_a_stop_marks_it_as_run():
    s, cap = _route(length=600.0, cruise=15.0)
    planner = SpeedPlanner()
    stop = StopPoint(s=200.0)
    planner.set_route(s, cap, [stop])
    planner.update(190.0, 12.0, 0.0, 0.0, following=False)
    planner.update(205.0, 12.0, 0.0, 1.0, following=False)
    assert stop.cleared and stop.ran


def _signal(red_until=None, green_until=None):
    def state(time):
        if red_until is not None:
            return "red" if time < red_until else "green"
        if time < green_until:
            return "green"
        return "yellow" if time < green_until + 4.0 else "red"
    return state


def test_planner_stops_for_red_and_goes_on_green():
    s, cap = _route(length=600.0, cruise=15.0)
    planner = SpeedPlanner()
    signal = StopPoint(s=200.0, kind="signal", state_fn=_signal(red_until=40.0))
    planner.set_route(s, cap, [signal])

    rows = _drive(planner, 70.0)
    waiting = rows[(rows[:, 2] < 0.05) & (rows[:, 0] > 5.0)]
    assert np.all(np.abs(waiting[:, 1] - 200.0) < 1.0)
    # Still there just before the light changes, gone soon after.
    assert waiting[-1, 0] >= 40.0
    assert waiting[-1, 0] <= 40.0 + planner.limits.signal_reaction + 1.5
    assert rows[-1, 1] > 300.0
    assert not signal.ran


def test_planner_drives_through_green_without_slowing():
    s, cap = _route(length=600.0, cruise=15.0)
    planner = SpeedPlanner()
    planner.set_route(s, cap, [StopPoint(s=200.0, kind="signal", state_fn=lambda t: "green")])
    rows = _drive(planner, 40.0)
    after_launch = rows[rows[:, 1] > 150.0]
    assert after_launch[:, 2].min() > 14.5


def test_late_yellow_is_run_but_early_yellow_is_stopped_for():
    s, cap = _route(length=600.0, cruise=15.0)

    late = SpeedPlanner()
    close = StopPoint(s=200.0, kind="signal", state_fn=lambda t: "yellow")
    late.set_route(s, cap, [close])
    late.update(190.0, 15.0, 0.0, 0.0, following=True)  # 10 m out at speed: cannot stop
    assert close.committed
    assert late.status.stop_kind is None

    early = SpeedPlanner()
    far = StopPoint(s=200.0, kind="signal", state_fn=lambda t: "yellow")
    early.set_route(s, cap, [far])
    early.update(100.0, 15.0, 0.0, 0.0, following=True)  # 100 m out: plenty of room
    assert not far.committed
    assert early.status.stop_kind == "signal"


def test_a_stop_begun_for_a_yellow_is_kept_to_however_the_sum_comes_out_nearer_the_line():
    s, cap = _route(length=600.0, cruise=15.0)
    planner = SpeedPlanner()
    light = StopPoint(s=200.0, kind="signal", state_fn=lambda t: "yellow")
    planner.set_route(s, cap, [light])
    planner.update(165.0, 10.5, 0.0, 0.0, following=True)     # 35 m out at 10.5 m/s: room to stop gently
    assert planner.status.stop_kind == "signal" and light.stopping
    # A moment on it has slowed less than it might have, and stopping now would take a shade
    # more than is comfortable: it still stops; it does not let go and reach the line at red.
    planner.update(181.0, 10.0, 0.0, 1.5, following=True)     # 19 m out: 2.63 m/s^2
    assert not light.committed
    assert planner.status.stop_kind == "signal"
    # The next green wipes the slate.
    light.state_fn = lambda t: "green"
    planner.update(185.0, 6.0, 0.0, 3.0, following=True)
    assert not light.stopping and not light.committed


def test_plan_is_held_while_followed_and_redrawn_while_not():
    s, cap = _route(length=600.0, cruise=15.0)
    held = SpeedPlanner()
    held.set_route(s, cap, [])
    _drive(held, 5.0, follow=True)
    assert held.replans == 1

    free = SpeedPlanner()
    free.set_route(s, cap, [])
    for i in range(100):
        free.update(10.0, 5.0, 0.0, i * 0.05, following=False)
    # Re-drawn from the car's own speed a few times a second.
    assert 15 <= free.replans <= 25
    assert free.target(10.0)[0] == pytest.approx(5.0, abs=0.01)


def test_following_car_far_off_the_plan_gets_a_new_plan():
    s, cap = _route(length=600.0, cruise=15.0)
    planner = SpeedPlanner()
    planner.set_route(s, cap, [])
    planner.update(0.0, 0.0, 0.0, 0.0, following=True)
    planner.update(100.0, 5.0, 0.0, 10.0, following=True)  # plan says ~15 m/s here
    assert planner.replans == 2
    assert planner.target(100.0)[0] == pytest.approx(5.0, abs=0.01)


def test_being_slightly_over_the_cap_does_not_make_the_next_stop_harsh():
    # Cruising a touch above the limit, with a stop well ahead: the stop is
    # still approached at comfortable braking, not the emergency rate.
    limits = ComfortLimits()
    s = np.arange(0.0, 200.0, 1.0)
    cap = np.full_like(s, 11.2)
    stop = StopPoint(s=55.0, kind="signal", dwell=1.0)
    profile = solve_profile(s, cap, v0=11.3, a0=0.15, stops=[stop], limits=limits)
    before = profile.s < 55.0
    assert profile.a[before].min() > -(limits.decel * 1.3)

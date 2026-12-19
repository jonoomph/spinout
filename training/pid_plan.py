"""The narrow contract shared by the teacher and the image planner."""
import numpy as np

from src.sim.control_api import FuturePreview, PlannerTarget, TelemetrySnapshot
from .sim import FPS

N = 31  # three seconds, including now
METRES = np.linspace(0., 60., N)
LANE_METRES = np.array([0., 2., 4., 6., 8., 10., 15., 20., 30., 40., 60.])
SCALE = np.array([.02, 5., 3., 1.], dtype=np.float32)
SIZE = 3 + N * len(SCALE)


def label(snapshot, planner=None):
    """Only the teacher can call this. Speed is relative to the measured vehicle speed."""
    t, f = snapshot.target, snapshot.future
    if len(f.speed) < N or not np.isclose(f.dt, 1 / FPS):
        raise ValueError("Expected at least three seconds of 10 Hz preview")
    samples = np.column_stack((f.curvature, f.speed, f.long_accel, f.roll_lataccel))[:N]
    if planner is not None:
        stations = planner._last_projection[0] + METRES
        samples[:, 0] = planner._curvatures_at(stations) + [planner.merge_at(s)[2] for s in stations]
        samples[stations > planner.s[-1], 0] = np.nan
    samples[:, 1] -= snapshot.state.v_ego
    stop = np.log1p(np.clip(t.stop_distance, 0., 100.)) / np.log(101.)
    return np.r_[t.lateral_error, t.heading_error * 10, stop, (samples / SCALE).ravel()].astype('f')


def decode(state, plan, *, distance_plan=False):
    """Construct fresh PID inputs. No simulator targets, preview or route are accepted."""
    if plan.shape != (SIZE,) or not np.isfinite(plan).all():
        raise ValueError("Invalid PID plan")
    offset, heading, stop = map(float, plan[:3])
    curve, speed, accel, bank = (plan[3:].reshape(N, 4).astype(float) * SCALE).T
    speed = np.maximum(0., speed + state.v_ego)
    distance = np.r_[0., np.cumsum((speed[1:] + speed[:-1]) * (.5 / FPS))]
    if distance_plan:
        # Preserve the game's time-indexed telemetry contract for both PIDs.
        curve = np.interp(distance, METRES, curve)
    lateral = curve * speed**2
    target = PlannerTarget(lateral_error=offset, heading_error=heading / 10,
                           stop_distance=np.inf if stop >= 1. else float(np.expm1(max(stop, 0.) * np.log(101.))),
                           speed=speed[0], long_accel=accel[0], curvature=curve[0],
                           lat_accel=lateral[0], roll_lataccel=bank[0])
    future = FuturePreview(curvature=tuple(curve), distance=tuple(distance), speed=tuple(speed),
                           long_accel=tuple(accel), lat_accel=tuple(lateral), roll_lataccel=tuple(bank),
                           dt=1 / FPS)
    return TelemetrySnapshot(state=state, target=target, future=future)


def path(snapshot, distance_plan=None):
    """Integrate left-positive curvature into the viewer's forward/right axes."""
    t, f = snapshot.target, snapshot.future
    if distance_plan is None:
        ds = np.diff(f.distance)
        k = np.asarray(f.curvature)
        speed, accel = f.speed, f.long_accel
    else:
        ds = np.diff(METRES)
        k = distance_plan[3::4].astype(float) * SCALE[0]
        # No speed prediction past the time horizon. Keep a final stop visible.
        speed = np.interp(METRES, f.distance, f.speed)
        accel = np.interp(METRES, f.distance, f.long_accel, right=np.nan)
    yaw = t.heading_error - np.r_[0., np.cumsum(ds * (k[:-1] + k[1:]) / 2)]
    mid = (yaw[1:] + yaw[:-1]) / 2
    x = np.r_[0., np.cumsum(ds * np.cos(mid))]
    y = t.lateral_error + np.r_[0., np.cumsum(ds * np.sin(mid))]
    return np.column_stack((x, y, speed, accel, yaw))


def sensors(state):
    return np.array([state.v_ego / 30., state.steering_angle * 3., state.yaw_rate * 3.], dtype='f')

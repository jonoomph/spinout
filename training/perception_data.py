"""Render paired road/wide observations and label the lane in the car's frame."""
import argparse
import hashlib

import numpy as np

from . import pid_plan
from .one_road import check_road
from .pid_trial import world
from .road_scale import TRAIN
from .score_pid import Oracle
from .signal_check import OUT
from .sim import FPS, Views, _drive, run_many

CACHE = OUT / "perception"
VALIDATION = (801, 802, 803, 804, 805)
TEST = (806, 807, 808, 809, 810)
STATIONS = pid_plan.LANE_METRES


def lane_geometry(route, station, origin, yaw):
    """Rightward displacement at distances along the road, in metres. Preserve gaps."""
    s = station + STATIONS
    right = np.array([np.cos(yaw), -np.sin(yaw)])
    curves = []
    for line in (route.points, route.lines[:, 1, ::2], route.lines[:, 2, ::2]):
        points = np.stack([np.interp(s, route.s, axis, right=np.nan) for axis in line.T], 1)
        curves.append((points - origin) @ right)
    return np.asarray(curves, dtype="f")


def capture(seed, folder=CACHE, cfg=None):
    from src.sim.device import Device

    env = world(seed, "country", cfg)
    check_road(env)
    device = Device(env)
    views = Views(device)
    rng = np.random.default_rng([seed, 67])
    frames, shifts = [], []
    noise = np.zeros(int(40 * FPS))
    for start in range(45, 350, 50):
        noise[start:start + rng.integers(7, 13)] = rng.choice([-1., 1.]) * rng.uniform(2., 4.)

    class Shifted:
        def image(self, spec):
            return env.render_camera(*self.pose, (spec.width, spec.height), spec.fov_deg)

    camera = Shifted()
    paired = Views(camera)

    class Teacher(Oracle):
        def step(self, telemetry, manual):
            if env.time + 1e-9 >= self.next_capture:
                state, t = telemetry.state, telemetry.target
                station = env._planner._last_projection[0]
                route = env.world.route
                base = np.asarray(env.car.body.pos)
                sensors = pid_plan.sensors(state)
                geometry = lane_geometry(route, station, base[[0, 2]], state.yaw)
                pose = np.array([t.road_lateral_error, 10 * t.road_heading_error], dtype="f")
                frames.append((*views(), sensors, pose, geometry))
                if len(frames) % 2 == 0:
                    # These independent views never enter recurrent history.
                    pos, forward, right, up = device.pose()
                    left = rng.uniform(-1.5, 1.5) if len(frames) % 8 else rng.choice([-1., 1.]) * 3.25
                    a = np.radians(rng.uniform(-8., 8.))
                    f = forward * np.cos(a) - right * np.sin(a)
                    r = right * np.cos(a) + forward * np.sin(a)
                    origin = base - left * right
                    camera.pose = (pos - left * right + (f - forward) * ((pos - base) @ forward), f, r, up)
                    yaw = np.arctan2(f[0], f[2])
                    heading = t.road_heading_error + state.yaw - yaw
                    heading = np.arctan2(np.sin(heading), np.cos(heading))
                    offset = t.road_lateral_error + left * np.cos(t.road_heading_error)
                    pose = np.array([offset, 10 * heading], dtype="f")
                    geometry = lane_geometry(route, station, origin[[0, 2]], yaw)
                    shifts.append((*paired(), sensors, pose, geometry))
            command = super().step(telemetry, manual)
            if telemetry.state.v_ego > 3:
                command.steer += noise[len(frames) - 1] / max(self.steer_gain(telemetry.state.v_ego), 10.)
            return command.clipped()

    env.attach_controller(Teacher())
    env._controller.enable()
    report = _drive(env, 40, lambda: None)
    if report["ended"] != "time" or report["violations"] or len(frames) != 40 * FPS:
        raise ValueError((seed, report))
    keys = ("road", "wide", "state", "pose", "geometry")
    data = {key: np.stack(col) for key, col in zip(keys, zip(*(frames + shifts)))}
    temp = folder / f"{seed}.partial.npz"
    np.savez(temp, continuous=len(frames), **data)
    temp.replace(folder / f"{seed}.npz")
    print(seed, len(frames), len(shifts), report["worst_off"], flush=True)
    return dict(geometry=hashlib.sha256(env.world.route.points.tobytes()).hexdigest(),
                lane_width=float(env._planner.plan_meta["lane_width"]), metres=report["metres"],
                worst_off=report["worst_off"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=TRAIN + VALIDATION + TEST)
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True, parents=True)
    run_many(capture, [(s,) for s in args.seeds], args.workers)

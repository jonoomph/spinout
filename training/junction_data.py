"""Sample junction perception from whole procedural drives. Truth only labels the images."""
import hashlib

import numpy as np

from .perception_data import lane_geometry
from .pid_plan import sensors
from .pid_trial import Oracle, world
from .practice import valid_reference
from .sim import ROAD_FOCAL, ROAD_HORIZON, SIZE, WIDE_FOV, Views, _drive

CLASSES = ("none", "sign", "red", "yellow", "green")
WIDE_FOCAL = SIZE[0] / (2 * np.tan(np.radians(WIDE_FOV / 2)))


def project(point, pose):
    """Pixel centres in the full narrow frame and wide frame, before the lane crop."""
    eye, forward, right, up = pose
    ray = point - eye
    depth = ray @ forward
    if depth <= .5:
        return np.full((2, 2), -1.)
    slope = np.array([ray @ right, -ray @ up]) / depth
    return np.array([[SIZE[0]/2, SIZE[1] - ROAD_HORIZON], [SIZE[0]/2, SIZE[1]/2]]) + (
        np.array([ROAD_FOCAL, WIDE_FOCAL])[:, None] * slope)


def labels(env, pose, station):
    """Nearest controlled approach. Use the painted station, before PID setback."""
    route = env.world.route
    marks = np.full((2, 2, 2), -1., dtype='f')
    kind, distance = 0, -1.
    for stop in route.stops:
        gap = stop["s"] - station
        if stop["kind"] not in ("stop_sign", "signal") or not 0 < gap <= 65:
            continue
        signs = env.road_signs
        thing = signs.things.get(stop["ref"])
        if thing is not None and thing.facing is not None and signs.can_see(thing, env.time):
            kind = CLASSES.index(thing.shows(env.time))
            marks[0] = project(thing.aim(env.time)[0], pose)
        idx = np.searchsorted(route.s, stop["s"])
        x, z = route.points[idx]
        paint = np.array([x, route.height[idx] + .035, z])
        if not signs._blocking().hides(pose[0], paint[None])[0]:
            marks[1] = project(paint, pose)
            distance = gap
        break
    return kind, distance, marks


def capture(seed, template, directory):
    from src.sim.device import Device
    env = world(seed, template)
    route = env.world.route
    rng = np.random.default_rng([seed, 138])
    device = Device(env)
    views = Views(device)
    frames, shifts, pairs = [], [], []
    ticks = 0
    last = -100.

    class Shifted:
        def image(self, spec):
            return env.render_camera(*self.pose, (spec.width, spec.height), spec.fov_deg)

    camera = Shifted()
    shifted = Views(camera)

    def sample(state, target, station):
        nonlocal last
        if station - last < .65:
            return
        last = station
        base = np.asarray(env.car.body.pos)
        pose = device.pose()
        road, wide = device.image(views.road), device.image(views.wide)
        kind, distance, marks = labels(env, pose, station)
        lines = lane_geometry(route, station, base[[0, 2]], state.yaw)
        lane = np.r_[target.road_lateral_error, 10 * target.road_heading_error, lines.ravel()]
        frames.append((road, wide, lane, kind, distance, marks, station, sensors(state)))
        if kind >= 2:
            # Re-render identical geometry in other phases. No synthetic images or actions.
            now = env.time
            seen = {kind}
            try:
                for delta in range(1, 91):
                    env.time = now + delta
                    other, _, points = labels(env, pose, station)
                    if other >= 2 and other not in seen:
                        pairs.append((len(frames)-1, device.image(views.road), device.image(views.wide),
                                      other, points[0]))
                        seen.add(other)
                    if len(seen) == 3:
                        break
            finally:
                env.time = now
        pos, f, r, u = pose
        left = rng.uniform(-2., 2.)
        angle = np.radians(rng.uniform(-7., 7.))
        forward = f * np.cos(angle) - r * np.sin(angle)
        right = r * np.cos(angle) + f * np.sin(angle)
        camera.pose = (pos - left*r + (forward - f) * ((pos - base) @ f), forward, right, u)
        yaw = np.arctan2(forward[0], forward[2])
        heading = target.road_heading_error + state.yaw - yaw
        heading = np.arctan2(np.sin(heading), np.cos(heading))
        offset = target.road_lateral_error + left * np.cos(target.road_heading_error)
        geometry = lane_geometry(route, station, (base - left*r)[[0, 2]], yaw)
        shifts.append((*shifted(), np.r_[offset, 10 * heading, geometry.ravel()]))

    class Teacher(Oracle):
        def step(self, telemetry, manual):
            nonlocal ticks
            if env.time + 1e-9 >= self.next_capture:
                if ticks % 4 == 0:
                    sample(telemetry.state, telemetry.target, env._planner._last_projection[0])
                ticks += 1
            return super().step(telemetry, manual)

    env.attach_controller(Teacher())
    env._controller.enable()
    result = _drive(env, 60 if template == "town" else 40, lambda: None)
    accepted = valid_reference(result) and not result["crash"] and len(frames) > 10
    report = dict(seed=seed, template=template, accepted=accepted, frames=len(frames), pairs=len(pairs),
                  geometry=hashlib.sha256(route.points.tobytes()).hexdigest(), drive=result,
                  approaches=[float(p["s"]) for p in route.stops if p["kind"] in ("stop_sign", "signal")])
    if accepted:
        data = dict(zip(("road", "wide", "lane", "kind", "distance", "marks", "station", "state"), map(np.stack, zip(*frames))))
        data.update(zip(("shift_road", "shift_wide", "shift_lane"), map(np.stack, zip(*shifts))))
        if pairs:
            data.update(zip(("index", "phase_road", "phase_wide", "phase_kind", "phase_marks"),
                            map(np.stack, zip(*pairs))))
        np.savez(directory / f"{seed}.npz", **data)
    print(seed, accepted, len(frames), len(pairs), flush=True)
    return report


def jump_samples(seed, directory):
    """Independent camera checks from the same approach picker as the game."""
    from src.sim.approach import Approach, targets
    from src.sim.device import Device

    env = world(seed, "town")
    device = Device(env)
    views = Views(device)
    rows = []
    for target in targets(env.world):
        phases = {"default": 0}
        if target.kind == "signal":
            point = next(s for s in env.world.route.stops if s["kind"] == "signal" and s["s"] == target.station)
            phases = {}
            for t in range(120):
                phases.setdefault(point["state_fn"](t), t)
        for lead, speed in ((60, 11), (40, 8), (25, 5), (12, 2)):
            for phase in phases.values():
                Approach(target, lead, speed, phase).start(env)
                station = env._planner._last_projection[0]
                if abs(station - max(0., target.station-lead)) > .1:
                    raise ValueError("Approach did not land at the requested station")
                kind, distance, marks = labels(env, device.pose(), station)
                rows.append((device.image(views.road), device.image(views.wide), kind, distance, marks))
    if rows:
        np.savez(directory / f"{seed}.npz", **dict(zip(("road", "wide", "kind", "distance", "marks"),
                                                        map(np.stack, zip(*rows)))))
    return dict(seed=seed, frames=len(rows), geometry=hashlib.sha256(env.world.route.points.tobytes()).hexdigest())

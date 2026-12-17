"""Cameras that film the car: from the roadside, a drone, beside a wheel and straight above.

    shots = Shots(env)
    view = shots.view("roadside", dt)       # View(position, forward, right, up, fov_deg, cut)

They only watch.  Nothing here is read by the car, the traffic or the driver,
and the ground is looked up without leaving a trace, so a drive is the same
whichever camera it is seen from.
"""

from __future__ import annotations

import math
from typing import List, NamedTuple, Optional, Tuple

import numpy as np

SHOTS = ("roadside", "drone", "wheel", "top")

UP = np.array([0.0, 1.0, 0.0])
# Roadside
AHEAD_S = 3.5                   # s of driving ahead of the car that the next place is looked for...
AHEAD_M = (38.0, 95.0)          # ...within these [m]
ASIDE = (7.0, 9.0, 12.0, 16.0)  # m from the line driven
EYE = (0.9, 1.6, 3.0)           # m above the ground, the lowest that sees the car
GONE_S, GONE_M = 3.0, 50.0      # it has driven off: this many seconds' worth, at least so far [m]
HIDDEN_S = 1.2                  # s out of sight before moving on
# Drone
DRONE_BACK, DRONE_UP = 11.5, 5.5
DRONE_ROOM = 2.0                # m kept from buildings
DRONE_FORESIGHT = (0.0, 0.8, 1.6)   # s ahead that it looks for what it must climb over
DRONE_CLIMB = 10.0              # m it climbs over things, before it rather tucks in behind the car
DRONE_TUCKS = (0.0, 0.4, 0.75, 1.0)
DRONE_LIFTS = (0.0, 3.0, 6.0, 10.0, 16.0, 24.0, 34.0)
# Top down
TOP_UP, TOP_PER_SPEED = 30.0, 1.0


class View(NamedTuple):
    position: np.ndarray
    forward: np.ndarray
    right: np.ndarray
    up: np.ndarray
    fov_deg: float              # vertical
    cut: bool                   # a new shot, not the last one moved on


def look(position, target, up=UP) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``forward, right, up`` of a camera at ``position`` with ``target`` in the middle of its picture."""
    forward = np.asarray(target, dtype=float) - position
    forward = forward / max(float(np.linalg.norm(forward)), 1e-9)
    right = np.cross(up, forward)
    size = float(np.linalg.norm(right))
    right = right / size if size > 1e-6 else np.array([1.0, 0.0, 0.0])
    return forward, right, np.cross(forward, right)


def ease(now, want, dt: float, over: float):
    """``now`` moved towards ``want``, most of the way in ``over`` seconds, whatever the frame rate."""
    return now + (want - now) * (1.0 - math.exp(-max(dt, 0.0) / over))


def boxes_between(a: np.ndarray, b: np.ndarray, box: np.ndarray) -> bool:
    """Whether the straight line from ``a`` to ``b`` goes through any of ``box`` (as ``collide.Obstacles.box``)."""
    if not len(box):
        return False
    sin, cos = np.sin(box[:, 2]), np.cos(box[:, 2])
    start, way = [], []
    for point, out in ((a, start), (b - a, way)):
        x, z = (point[0] - box[:, 0], point[2] - box[:, 1]) if out is start else (point[0], point[2])
        out += [x * sin + z * cos, x * cos - z * sin]
    start.append(a[1] - 0.5 * (box[:, 5] + box[:, 6]))
    way.append(np.full(len(box), b[1] - a[1]))
    half = np.stack([box[:, 3], box[:, 4], 0.5 * (box[:, 6] - box[:, 5])])
    start, way = np.stack(start), np.stack(np.broadcast_arrays(*way))
    way = np.where(np.abs(way) < 1e-9, 1e-9, way)
    one, other = (-half - start) / way, (half - start) / way
    enters, leaves = np.minimum(one, other).max(axis=0), np.maximum(one, other).min(axis=0)
    return bool(np.any((leaves > np.maximum(enters, 0.0)) & (enters < 1.0)))


class Shots:
    """Where each camera is, from one picture to the next."""

    def __init__(self, env) -> None:
        self.env = env
        self.rng = np.random.default_rng([int(env.cfg.get("seed") or 0) & 0xFFFFFFFF, 6151])
        self.shot: Optional[str] = None
        self.car = None
        self.at = np.zeros(3)

    def view(self, shot: str, dt: float) -> View:
        """The picture ``shot`` takes now, ``dt`` seconds after the last."""
        env = self.env
        body = env.car.body
        self.middle = np.array(body.pos, dtype=float)
        self.velocity = np.array(body.vel, dtype=float)
        self.speed = float(np.linalg.norm(self.velocity))
        nose = body.rot.rotate(np.array([0.0, 0.0, 1.0]))
        self.heading = math.atan2(nose[0], nose[2])
        # Another shot, another car, or the car put down somewhere else.
        moved = float(np.linalg.norm(self.middle - self.at))
        fresh = shot != self.shot or env.car is not self.car or moved > 5.0 + 2.0 * self.speed * max(dt, 0.1)
        self.shot, self.car, self.at = shot, env.car, self.middle
        road = getattr(env.terrain, "road_surface", None)
        places = road.places() if hasattr(road, "places") else None
        try:
            return getattr(self, "_" + shot)(max(float(dt), 0.0), fresh)
        finally:
            if places is not None:
                road.return_to(places)

    # -- what is in the way ------------------------------------------------

    def _ground(self, x: float, z: float) -> float:
        terrain = self.env.terrain
        x = min(max(float(x), 0.0), float(terrain.width) - 1e-3)
        z = min(max(float(z), 0.0), float(terrain.height) - 1e-3)
        height = float(terrain.get_height(x, z))
        return height if math.isfinite(height) else float(self.middle[1])

    def _boxes(self) -> np.ndarray:
        obstacles = getattr(self.env, "obstacles", None)
        return obstacles.box if obstacles is not None else np.zeros((0, 7))

    def _sees(self, eye: np.ndarray, target: np.ndarray) -> bool:
        """Whether nothing solid stands between: no building, wall or hill."""
        if boxes_between(eye, target, self._boxes()):
            return False
        count = int(min(max(np.linalg.norm(target - eye) / 6.0, 3.0), 16.0))
        for k in range(1, count):
            x, y, z = eye + (target - eye) * (k / count)
            if self._ground(x, z) > y:
                return False
        return True

    # -- from the side of the road -----------------------------------------

    def _line_ahead(self, reach: float) -> Tuple[np.ndarray, np.ndarray]:
        """The place ``reach`` metres on, and the way the road goes there: along the route, if the car is on it."""
        route = getattr(getattr(self.env, "world", None), "route", None)
        seen = getattr(self.env._planner, "_last_projection", None) if getattr(self.env, "_planner", None) else None
        if route is not None and seen is not None:
            s = float(seen[0])
            point = lambda at: np.array([np.interp(at, route.s, route.points[:, 0]), np.interp(at, route.s, route.height),
                                         np.interp(at, route.s, route.points[:, 1])])
            if np.linalg.norm((point(s) - self.middle)[[0, 2]]) < 15.0 and s + 15.0 < route.length:
                at = min(s + reach, route.length - 1.0)
                way = point(min(at + 1.0, route.length)) - point(at - 2.0)
                facing = point(min(s + 2.0, route.length)) - point(s)
                if facing[0] * math.sin(self.heading) + facing[2] * math.cos(self.heading) > 0.0:
                    return point(at), way / max(float(np.hypot(way[0], way[2])), 1e-9)
        way = np.array([math.sin(self.heading), 0.0, math.cos(self.heading)])
        return self.middle + way * reach, way

    def _bystanders(self) -> np.ndarray:
        """Where people and parked cars are."""
        traffic = getattr(self.env, "traffic", None)
        if traffic is None:
            return np.zeros((0, 2))
        rows = [np.column_stack([traffic.wx, traffic.wz])] if traffic.wn else []
        if len(traffic.parked):
            rows.append(np.column_stack([traffic.parked.x, traffic.parked.z]))
        return np.concatenate(rows) if rows else np.zeros((0, 2))

    def _place(self) -> np.ndarray:
        """Somewhere beside the road ahead with a clear view of the car coming."""
        reach = min(max(AHEAD_S * self.speed, AHEAD_M[0]), AHEAD_M[1])
        obstacles = getattr(self.env, "obstacles", None)
        post = obstacles.post if obstacles is not None else np.zeros((0, 5))
        road = getattr(self.env.terrain, "road_surface", None)
        crowd = self._bystanders()
        best, best_score = None, -math.inf
        for share in (1.0, 0.75, 1.25, 0.5):
            on, way = self._line_ahead(reach * share)
            half_way, _ = self._line_ahead(0.5 * reach * share)
            for side in self.rng.permutation([-1.0, 1.0]):
                for aside in ASIDE:
                    x, z = on[0] - side * way[2] * aside, on[2] + side * way[0] * aside
                    if not (2.0 < x < self.env.terrain.width - 2.0 and 2.0 < z < self.env.terrain.height - 2.0):
                        continue
                    hit = road.query(x, z, False, None, None) if hasattr(road, "query") else None
                    score = -0.15 * aside - 2.0 * abs(share - 1.0)
                    if hit is not None and hit[1]:
                        score -= 6.0                                # in the road
                    if len(post) and np.min(np.hypot(post[:, 0] - x, post[:, 1] - z) - post[:, 2]) < 2.5:
                        score -= 3.0                                # up against a tree or a pole
                    if len(crowd) and np.min(np.hypot(crowd[:, 0] - x, crowd[:, 1] - z)) < 5.0:
                        score -= 3.0                                # someone about to fill the picture
                    low = max(self._ground(x, z), float(on[1]) - 0.5)    # (beside a bridge: level with it)
                    for eye in EYE:
                        at = np.array([x, low + eye, z])
                        seen = sum(self._sees(at, target + 0.8 * UP) for target in (self.middle, half_way, on))
                        if seen == 3 or eye == EYE[-1]:
                            break
                    score += 4.0 * seen - 0.3 * eye
                    if score > best_score:
                        best, best_score = at, score
            if best_score > 8.0:
                break                                               # good enough
        return best if best is not None else self.middle + np.array([8.0, 2.0, 8.0])

    def _roadside(self, dt: float, fresh: bool) -> View:
        target = self.middle + 0.25 * UP
        if not fresh:
            away = target - self.spot
            apart = float(np.linalg.norm(away))
            leaving = float(away @ self.velocity) > 0.5 * apart
            self.hidden = 0.0 if self._sees(self.spot, target + 0.5 * UP) else self.hidden + dt
            fresh = (leaving and apart > max(GONE_S * self.speed, GONE_M)) or self.hidden > HIDDEN_S
        if fresh:
            self.spot, self.hidden = self._place(), 0.0
        apart = max(float(np.linalg.norm(target - self.spot)), 1.0)
        # A long lens far off and a wide one close to: the car grows as it comes, but less than it would.
        fov = math.degrees(2.0 * math.atan((2.6 + 0.045 * apart) / apart))
        fov = min(max(fov, 9.0), 50.0)
        self.fov = fov if fresh else ease(self.fov, fov, dt, 0.25)
        return View(self.spot.copy(), *look(self.spot, target), self.fov, fresh)

    # -- from a drone --------------------------------------------------------

    def _wide(self) -> np.ndarray:
        """The buildings with their eaves and porches, and room to pass them."""
        box = self._boxes()
        return box + np.array([0.0, 0.0, 0.0, DRONE_ROOM, DRONE_ROOM, 0.0, DRONE_ROOM]) if len(box) else box

    def _within(self, eye: np.ndarray) -> bool:
        return boxes_between(eye, eye + 0.01 * UP, self._wide())

    def _lift(self, place: np.ndarray, car: np.ndarray) -> float:
        """How much higher than ``place`` the drone has to be to see ``car``."""
        for lift in DRONE_LIFTS:
            eye = place + lift * UP
            if (eye[1] > self._ground(eye[0], eye[2]) + 2.5 and not self._within(eye)
                    and self._sees(eye, car + UP)):
                return lift
        return DRONE_LIFTS[-1]

    def _drone(self, dt: float, fresh: bool) -> View:
        if fresh:
            self.clock, self.behind, self.lift, self.level = 0.0, self.heading, 0.0, float(self.middle[1])
        self.clock += dt
        turned = (self.heading - self.behind + math.pi) % (2.0 * math.pi) - math.pi
        self.behind = ease(self.behind, self.behind + turned, dt, 1.4)
        self.level = ease(self.level, float(self.middle[1]), dt, 0.5)
        # Swinging slowly from one side to the other, rising and sinking, never twice alike.
        swing = 1.05 * math.sin(self.clock * 0.16)
        back = DRONE_BACK + 3.0 * math.sin(self.clock * 0.11) + 0.12 * self.speed
        up = DRONE_UP + 2.5 * math.sin(self.clock * 0.13 + 1.0)
        car = np.array([self.middle[0], self.level, self.middle[2]])

        def place(tuck: float) -> np.ndarray:
            """Where it flies: ``tuck`` 0 out to the side, 1 close behind the car, over the road."""
            way, off = self.behind + swing * (1.0 - tuck), back * (1.0 - 0.45 * tuck)
            return car + np.array([-math.sin(way) * off, up, -math.cos(way) * off])

        # Over whatever would be in the way, or, where that is too tall, in behind the car.
        for tuck in DRONE_TUCKS:
            lift = 0.0
            for on in DRONE_FORESIGHT:
                lift = max(lift, self._lift(place(tuck) + on * self.velocity, car + on * self.velocity))
                if lift > DRONE_CLIMB:
                    break
            if lift <= DRONE_CLIMB:
                break
        if fresh:
            self.tuck, self.lift = tuck, lift
        self.tuck = ease(self.tuck, tuck, dt, 0.6 if tuck > self.tuck else 2.5)
        self.lift = ease(self.lift, lift, dt, 0.5 if lift > self.lift else 2.5)
        eye = place(self.tuck) + self.lift * UP
        if self._within(eye):
            # No time left to get clear: there at once, or straight over the car.
            self.tuck, self.lift = tuck, self._lift(place(tuck), car)
            eye = place(self.tuck) + self.lift * UP
            if self._within(eye):
                eye = car + np.array([-math.sin(self.behind) * 3.0, 12.0, -math.cos(self.behind) * 3.0])
        eye[1] = max(eye[1], self._ground(eye[0], eye[2]) + 1.5)
        ahead = np.array([math.sin(self.behind), 0.0, math.cos(self.behind)]) * min(0.35 * self.speed, 6.0)
        return View(eye, *look(eye, car + ahead + 0.5 * UP), 52.0, fresh)

    # -- beside a front wheel ------------------------------------------------

    def _wheel(self, dt: float, fresh: bool) -> View:
        body = self.env.car.body
        convention = getattr(getattr(self.env, "world", None), "convention", None)
        side = 1.0 if getattr(convention, "drive_side", "right") == "left" else -1.0      # the road's side, not the kerb's
        wheel = next((w for w in self.env.car.wheels if w.is_front and w.rel_pos[0] * side > 0.0), self.env.car.wheels[0])
        x, y, z = (float(v) for v in wheel.rel_pos)
        y -= 0.3
        # Fixed to the body: the wheel steers, turns and rides its spring in front of it.
        place = self.middle + body.rot.rotate(np.array([x + side * 0.95, y + 0.12, z - 1.25]))
        target = self.middle + body.rot.rotate(np.array([x + side * 0.12, y + 0.08, z + 0.35]))
        place[1] = max(place[1], self._ground(place[0], place[2]) + 0.18)
        return View(place, *look(place, target, body.rot.rotate(UP)), 58.0, fresh)

    # -- from straight above -------------------------------------------------

    def _top(self, dt: float, fresh: bool) -> View:
        flat = np.array([self.velocity[0], 0.0, self.velocity[2]])
        height = TOP_UP + TOP_PER_SPEED * self.speed
        box = self._boxes()
        if len(box):
            near = np.hypot(box[:, 0] - self.middle[0], box[:, 1] - self.middle[2]) < np.hypot(box[:, 3], box[:, 4]) + 12.0
            if near.any():
                height = max(height, float(box[near, 6].max()) - float(self.middle[1]) + 12.0)
        if fresh:
            self.height, self.lead, self.level = height, flat * 0.5, float(self.middle[1])
        self.height = ease(self.height, height, dt, 1.5)
        self.lead = ease(self.lead, flat * 0.5, dt, 0.9)
        self.level = ease(self.level, float(self.middle[1]), dt, 0.5)
        place = np.array([self.middle[0], self.level + self.height, self.middle[2]]) + self.lead
        # North stays up: the car turns, and the map does not.
        north = np.array(getattr(self.env.render_ctx, "compass_north", (0.0, 0.0, 1.0)), dtype=float)
        north[1] = 0.0
        north = north / max(float(np.linalg.norm(north)), 1e-9)
        down = -UP
        return View(place, down, np.cross(north, down), north, 46.0, fresh)


__all__ = ["SHOTS", "Shots", "View", "boxes_between", "ease", "look"]

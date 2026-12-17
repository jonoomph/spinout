"""What the driver knows of the road users about it: the truth, played fair.

The built-in planner is the expert a model will learn from, so it may know
where everything really is (no radar noise), but only what a driver could
know too, or the model, seeing just the cameras, would learn to brake for
nothing:

- Only what is in view: inside the wide camera's field of view and not hidden
  behind another vehicle, and no further off than the weather and, for whoever
  has no lights, the dark let it be seen (:func:`sight_in`).
- A driver's reaction time: everything is known as it was ``reaction_s`` ago,
  carried on to now at the speed it had then.  Something that steps out, or
  comes from behind a van, is reacted to that much later, as a person would.
- What it is doing, as well as where it is: whether it is speeding up or slowing down,
  from watching it for a moment.
- A short memory: what drops out of view (behind a bus, say) is carried on
  from when it was last seen, for ``memory_s``, not followed by its truth.

One look costs a few small array operations: the traffic is already kept as
arrays of boxes, and only those near the car are taken.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

import numpy as np

from .fast import clip
from .carmodel import mount_pose
from .traffic.sim import VEHICLE

#: Kind of things standing in the road: cones, barrels, bins (see :mod:`src.sim.scenario`).
THING = 7
#: Kind of an animal or a bird (see :mod:`src.sim.wildlife`).
ANIMAL = 9
#: Kinds, as the radar reports them: vehicle, person, cyclist, things standing in the road, animals.
ROAD_USERS = (4, 5, 6, THING, ANIMAL)


@dataclass
class FairPlay:
    """How much of the truth the driver gets.

      fov_deg: width of view, the wide camera's [deg]
      watch_s: how long something is watched to tell whether it is speeding up or slowing [s]
      reaction_s: how late everything is known [s]
      memory_s: how long something out of view is still kept in mind [s]
      reach_m: how far about the car anything is taken notice of [m]
      occlude: whether vehicles hide what is behind them
    """

    fov_deg: float = 120.0
    watch_s: float = 0.3
    reaction_s: float = 0.5
    memory_s: float = 1.5
    reach_m: float = 160.0
    occlude: bool = True


#: How far off things are lost in rain or mist, as a share of 1 / the fog's density (what is left
#: of a thing is ``exp(-(density * metres) ** 2)``, see ``render.py``): 0.3 of a person, a car or a
#: sign, which are dull (a stop sign in the long-range picture is a faint shape there, and nothing
#: a quarter further on).  A traffic light's lit lamp is drawn to carry: it is plain at 155 m in the
#: worst downpour, so no weather there is hides one within reach.
DULL_FADES, LAMP_FADES = 1.1, 1.9


#: How far off the headlights show someone who has no light of their own, a share of their range: at
#: 35 m they stand out in the long-range picture, at 45 m next to nothing is left of them.
BEAM_SHOWS = 0.9
#: The sun this high (``sky.sun_height``) still shows them as by day; this low, only the headlights do
#: (6:25 and 7 in the evening), full moon and town lights or not.
DUSK, DARK = -0.10, -0.25


def sight_in(env, reach: float, lit: bool = False, dark: bool = False) -> float:
    """How far off the camera can make a thing out, the weather and the hour being what they are [m],
    ``reach`` at most.

    ``lit``: a lamp that is on.  ``dark``: something with no light of its own, that does not
    throw the headlights back as a sign does (people, animals, things in the road).  From the
    weather itself, not from the renderer, so that the driver knows the same with and
    without pictures.
    """
    from .sky import DUSTY, SkyLook, fog_density, sun_height

    raining = getattr(env, "precipitation", "none") == "rain"
    rain = float(clip(getattr(env, "precipitation_strength", 0.0), 0.0, 1.0)) if raining else 0.0
    key = (rain, getattr(env, "weather", "dry") == "wet", getattr(env, "terrain_type", None) in DUSTY,
           float(getattr(env, "sun_hour", 12.0)))
    cached = getattr(env, "_air", None)
    if cached is None or cached[0] != key:
        sun = sun_height(key[3])
        density = fog_density(getattr(env, "sky_look", None) or SkyLook(), sun, *key[:3])
        cached = (key, density, float(clip((DUSK - sun) / (DUSK - DARK), 0.0, 1.0)))
        env._air = cached
    _, density, night = cached
    reach = min(reach, (LAMP_FADES if lit else DULL_FADES) / density)
    if dark and night > 0.0:
        from .environment import HEADLIGHT_RANGE_M

        reach = min(reach, reach + (BEAM_SHOWS * HEADLIGHT_RANGE_M - reach) * night)
    return reach


#: The height taken for whatever does not say: well above any car's underside [m].
TALL = 2.0

@dataclass
class Known:
    """Road users as the driver knows them, in the car's frame (one entry each).

    ``ahead`` is from the front of the car (the radar's mount) to the nearest
    part of each, along the car's heading [m], negative behind; ``left`` its
    nearest part sideways, left-positive, from the car's own axis [m] (zero
    when it spans the axis); ``speed`` and ``cross`` its velocity along the
    car's heading and to its left [m/s]; ``accel`` how fast it is gaining speed, or
    losing it (negative) [m/s^2]; ``kind`` 4 vehicle, 5 person,
    6 cyclist; ``half_len`` and ``half_wid`` its size; ``uid`` who it is.
    ``centre_ahead`` and ``centre_left`` place its middle.
    """

    uid: np.ndarray
    kind: np.ndarray
    ahead: np.ndarray
    left: np.ndarray
    centre_ahead: np.ndarray
    centre_left: np.ndarray
    speed: np.ndarray
    cross: np.ndarray
    half_len: np.ndarray
    half_wid: np.ndarray
    heading: np.ndarray            # its heading less the car's [rad]
    accel: Optional[np.ndarray] = None
    turn: Optional[np.ndarray] = None         # how fast its road is turning it, to the right positive [rad/s]
    signal: Optional[np.ndarray] = None       # the turn signal it shows: +1 left, -1 right, 0 none
    height: Optional[np.ndarray] = None       # how high it stands off the road [m]; a hole, how deep (negative)
    parked: Optional[np.ndarray] = None       # a vehicle left at the side of the road: 1 parked, 2 with its hazard lights on
    flies: Optional[np.ndarray] = None        # 1: a bird (plain to see), which may well fly off as the car comes

    def __post_init__(self) -> None:
        if self.accel is None:
            self.accel = np.zeros(len(self.uid))
        if self.turn is None:
            self.turn = np.zeros(len(self.uid))
        if self.signal is None:
            self.signal = np.zeros(len(self.uid))
        if self.height is None:
            self.height = np.full(len(self.uid), TALL)
        if self.parked is None:
            self.parked = np.zeros(len(self.uid))
        if self.flies is None:
            self.flies = np.zeros(len(self.uid))

    def __len__(self) -> int:
        return len(self.uid)

    def take(self, mask) -> "Known":
        return Known(**{k: v[mask] for k, v in self.__dict__.items()})


_TURN_MOST = 0.8         # rad/s, the most turn a road user is taken to keep up
_BRAKE_MOST, _GATHER_MOST = 8.0, 3.0      # m/s^2, the most slowing and gathering of speed believed of anything


def _empty() -> Known:
    z = np.zeros(0)
    return Known(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), z, z, z, z, z, z, z, z, z)


def boxes_of(env) -> Optional[Dict[str, np.ndarray]]:
    """Every road user as boxes on the ground (see ``Traffic.boxes``), or None."""
    traffic = getattr(env, "traffic", None)
    parts = []
    if traffic is not None:
        parts.append(traffic.boxes())
    props = getattr(env, "props", None)
    if props is not None:
        parts.append(props.boxes())
    debris = getattr(env, "debris", None)
    if debris is not None and len(debris):
        parts.append(debris.boxes())
    holes = getattr(env, "holes", None)
    if holes is not None and len(holes):
        parts.append(holes.boxes())
    wildlife = getattr(env, "wildlife", None)
    if wildlife is not None and len(wildlife):
        parts.append(wildlife.boxes())
    if not parts:
        return None
    for p in parts:
        # How fast each is turning with its road [rad/s], and the signal it shows: nothing, for what does not say.
        p.setdefault("turn", np.zeros(len(p["x"])))
        p.setdefault("signal", np.zeros(len(p["x"])))
        p.setdefault("height", np.full(len(p["x"]), TALL))         # (anyone, any vehicle: taller than a car's underside)
        p.setdefault("parked", np.zeros(len(p["x"])))
        p.setdefault("top", np.full(len(p["x"]), TALL))
        p.setdefault("flies", np.zeros(len(p["x"])))
    if len(parts) == 1:
        return parts[0]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def _hidden(eye: np.ndarray, targets: np.ndarray, centre: np.ndarray, axis: np.ndarray,
            half_len: np.ndarray, half_wid: np.ndarray, own: np.ndarray) -> np.ndarray:
    """Whether the sight line from ``eye`` to each target passes through a vehicle box.

    ``targets`` is ``(n, 2)``; the boxes ``centre`` ``(m, 2)``, ``axis`` their
    unit heading ``(m, 2)``.  ``own[i]`` is the box index of target ``i``
    itself (never its own cover), or -1.
    """
    n, m = len(targets), len(centre)
    if n == 0 or m == 0:
        return np.zeros(n, dtype=bool)
    d = targets - eye                                          # (n, 2)
    rel = eye[None, :] - centre                                # (m, 2)
    normal = np.column_stack([-axis[:, 1], axis[:, 0]])
    # The segment eye + t d, t in [0, 1), in each box's frame: slabs along and across.
    o_a, o_c = np.einsum("mk,mk->m", rel, axis), np.einsum("mk,mk->m", rel, normal)
    d_a, d_c = d @ axis.T, d @ normal.T                        # (n, m)
    lo = np.zeros((n, m))
    hi = np.full((n, m), 0.97)                                 # stop short of the target itself
    for o, dd, h in ((o_a, d_a, half_len), (o_c, d_c, half_wid)):
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (-h[None, :] - o[None, :]) / dd
            t2 = (h[None, :] - o[None, :]) / dd
        flat = np.abs(dd) < 1e-9
        inside = np.abs(o)[None, :] <= h[None, :]
        t_min = np.where(flat, np.where(inside, -np.inf, np.inf), np.minimum(t1, t2))
        t_max = np.where(flat, np.where(inside, np.inf, -np.inf), np.maximum(t1, t2))
        lo, hi = np.maximum(lo, t_min), np.minimum(hi, t_max)
    hit = lo <= hi
    if np.any(own >= 0):
        rows = np.flatnonzero(own >= 0)
        hit[rows, own[rows]] = False
    return hit.any(axis=1)


class TruthView:
    """Knows the road users about the car, as a driver would.  Call :meth:`look` once a control period."""

    def __init__(self, fair: Optional[FairPlay] = None) -> None:
        self.fair = fair or FairPlay()
        self.reset()

    def reset(self) -> None:
        # Snapshots of what was in view: (time, uid, x, z, vx, vz, yaw, half_len, half_wid, kind).
        self._past: Deque[Tuple[float, Dict[str, np.ndarray]]] = deque()
        self._env = None
        self.known: Known = _empty()

    # ------------------------------------------------------------------
    def _snapshot(self, env, boxes: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """What is in view now (true positions), for use ``reaction_s`` later."""
        f = self.fair
        eye, forward, _, _ = mount_pose(env.car, "camera")
        e = np.array([eye[0], eye[2]])
        fw = np.array([forward[0], forward[2]])
        fw /= max(float(np.linalg.norm(fw)), 1e-9)
        x, z = boxes["x"], boxes["z"]
        rel = np.column_stack([x - e[0], z - e[1]])
        dist = np.hypot(rel[:, 0], rel[:, 1])
        # Vehicles show their lamps at night; nobody and nothing else has any.
        near = np.flatnonzero(dist < np.where(boxes["klass"] == VEHICLE, sight_in(env, f.reach_m),
                                              sight_in(env, f.reach_m, dark=True)))
        if near.size:
            cos = (rel[near] @ fw) / np.maximum(dist[near], 1e-6)
            # Anything touching the car is known whatever the angle.
            in_view = (cos >= math.cos(math.radians(0.5 * f.fov_deg))) | (dist[near] < 3.0)
            near = near[in_view]
        if near.size and f.occlude:
            cars = np.flatnonzero((boxes["klass"] == VEHICLE) & (dist < f.reach_m))
            if cars.size:
                yaw = boxes["yaw"][cars]
                axis = np.column_stack([np.sin(yaw), np.cos(yaw)])
                index = {int(c): j for j, c in enumerate(cars)}
                own = np.array([index.get(int(i), -1) for i in near])
                # Seen if any of it is: its middle, or a corner (the side of the second car of a
                # parked row shows past the first, though its middle does not).
                fy = boxes["yaw"][near]
                ax, az = np.sin(fy) * boxes["half_len"][near], np.cos(fy) * boxes["half_len"][near]
                wx, wz = np.cos(fy) * boxes["half_wid"][near], -np.sin(fy) * boxes["half_wid"][near]
                hidden = np.ones(len(near), dtype=bool)
                for along, across in ((0.0, 0.0), (0.9, 0.9), (0.9, -0.9), (-0.9, 0.9), (-0.9, -0.9)):
                    targets = np.column_stack([x[near] + along * ax + across * wx, z[near] + along * az + across * wz])
                    hidden &= _hidden(e, targets, np.column_stack([x[cars], z[cars]]), axis,
                                      boxes["half_len"][cars], boxes["half_wid"][cars], own)
                near = near[~hidden]
        return {k: np.asarray(boxes[k])[near] for k in
                ("uid", "x", "z", "vx", "vz", "yaw", "half_len", "half_wid", "klass", "turn", "signal", "height", "parked", "flies")}

    def look(self, env) -> Known:
        """Update and return :attr:`known`: road users as the driver knows them now."""
        if env is not self._env:
            self.reset()
            self._env = env
        car = getattr(env, "car", None)
        boxes = boxes_of(env)
        if car is None or boxes is None:
            self.known = _empty()
            return self.known
        now = float(env.time)
        f = self.fair
        self._past.append((now, self._snapshot(env, boxes)))
        while self._past and self._past[0][0] < now - f.reaction_s - f.memory_s - 1e-6:
            self._past.popleft()
        # The latest sighting of each, from those at least reaction_s old.
        seen_at: Dict[int, Tuple[float, Dict[str, np.ndarray], int]] = {}
        old = []
        for t, snap in self._past:
            if t > now - f.reaction_s + 1e-6:
                break
            old.append((t, snap))
            for j, uid in enumerate(snap["uid"]):
                seen_at[int(uid)] = (t, snap, j)
        # How fast each was gaining or losing speed, from the latest look and one a moment before.
        gaining: Dict[int, float] = {}
        before = [k for k in range(len(old) - 1) if old[k][0] <= old[-1][0] - f.watch_s + 1e-6]
        if before:
            (t1, late), (t0, early) = old[-1], old[before[-1]]
            _, i1, i0 = np.intersect1d(late["uid"], early["uid"], return_indices=True)
            change = (np.hypot(late["vx"][i1], late["vz"][i1]) - np.hypot(early["vx"][i0], early["vz"][i0])) / (t1 - t0)
            gaining = {int(w): float(a) for w, a in zip(late["uid"][i1], change) if t1 == seen_at[int(w)][0]}
        if not seen_at:
            self.known = _empty()
            return self.known
        rows = []
        for uid, (t, snap, j) in seen_at.items():
            age = now - t
            x, z, vx, vz, yaw = (float(snap[k][j]) for k in ("x", "z", "vx", "vz", "yaw"))
            # It is taken to carry on as it was going when seen: round the bend its road was
            # taking it, not straight off it.  (Straight on, a car coming round a bend is put on
            # the inside of it, in the other lane and pointing across the road.)
            turn = float(clip(snap["turn"][j], -_TURN_MOST, _TURN_MOST))
            # ...and to have gone on gaining or losing speed as it was (a car braking to a stop
            # has not carried on at the speed it was last seen doing).
            # Only slowing is carried on (it ends at a standstill); whether something that
            # has just set off will go on gathering speed is for whoever uses this to judge.
            speed, accel = math.hypot(vx, vz), float(clip(gaining.get(uid, 0.0), -_BRAKE_MOST, _GATHER_MOST))
            now_speed = max(speed + min(accel, 0.0) * age, 0.0)
            went = 0.5 * (speed + now_speed) / speed if speed > 1e-3 else 1.0      # share of the way it would have gone
            keeps = now_speed / speed if speed > 1e-3 else 1.0
            if abs(turn) > 1e-3:
                h0 = math.atan2(vx, vz)
                h1 = h0 + turn * age
                x += went * speed * (math.cos(h0) - math.cos(h1)) / turn
                z += went * speed * (math.sin(h1) - math.sin(h0)) / turn
                vx, vz, yaw = now_speed * math.sin(h1), now_speed * math.cos(h1), yaw + turn * age
            else:
                x, z = x + went * vx * age, z + went * vz * age
                vx, vz = keeps * vx, keeps * vz
            rows.append((uid, x, z, vx, vz, yaw, snap["half_len"][j], snap["half_wid"][j], snap["klass"][j], accel, turn,
                         snap["signal"][j], snap["height"][j], snap["parked"][j], snap["flies"][j]))
        a = np.array(rows, dtype=float)
        self.known = self._in_car_frame(env, a)
        return self.known

    @staticmethod
    def _in_car_frame(env, a: np.ndarray) -> Known:
        nose, forward, right, _ = mount_pose(env.car, "radar")
        fw = np.array([forward[0], forward[2]])
        fw /= max(float(np.linalg.norm(fw)), 1e-9)
        rt = np.array([right[0], right[2]])
        rt /= max(float(np.linalg.norm(rt)), 1e-9)
        rel = a[:, 1:3] - np.array([nose[0], nose[2]])
        c_ahead = rel @ fw
        c_left = -(rel @ rt)
        vel = a[:, 3:5]
        speed, cross = vel @ fw, -(vel @ rt)
        own_heading = math.atan2(fw[0], fw[1])
        heading = (a[:, 5] - own_heading + math.pi) % (2.0 * math.pi) - math.pi
        hl, hw = a[:, 6], a[:, 7]
        s, c = np.abs(np.sin(heading)), np.abs(np.cos(heading))
        ext_ahead, ext_left = hl * c + hw * s, hl * s + hw * c
        ahead = np.where(np.abs(c_ahead) <= ext_ahead, 0.0, c_ahead - np.sign(c_ahead) * ext_ahead)
        left = np.where(np.abs(c_left) <= ext_left, 0.0, c_left - np.sign(c_left) * ext_left)
        return Known(uid=a[:, 0].astype(np.int64), kind=a[:, 8].astype(np.int64), ahead=ahead, left=left,
                     centre_ahead=c_ahead, centre_left=c_left, speed=speed, cross=cross,
                     half_len=hl, half_wid=hw, heading=heading,
                     accel=a[:, 9] if a.shape[1] > 9 else None, turn=a[:, 10] if a.shape[1] > 10 else None,
                     signal=a[:, 11] if a.shape[1] > 11 else None, height=a[:, 12] if a.shape[1] > 12 else None,
                     parked=a[:, 13] if a.shape[1] > 13 else None, flies=a[:, 14] if a.shape[1] > 14 else None)


__all__ = ["ANIMAL", "FairPlay", "Known", "ROAD_USERS", "THING", "TruthView", "boxes_of", "sight_in"]

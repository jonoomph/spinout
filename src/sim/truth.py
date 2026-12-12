"""What the driver knows of the road users about it: the truth, played fair.

The built-in planner is the expert a model will learn from, so it may know
where everything really is (no radar noise), but only what a driver could
know too, or the model, seeing just the cameras, would learn to brake for
nothing:

- Only what is in view: inside the wide camera's field of view and not hidden
  behind another vehicle.
- A driver's reaction time: everything is known as it was ``reaction_s`` ago,
  carried on to now at the speed it had then.  Something that steps out, or
  comes from behind a van, is reacted to that much later, as a person would.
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

from .carmodel import mount_pose
from .traffic.sim import VEHICLE

#: Kind of things standing in the road: cones, barrels, bins (see :mod:`src.sim.scenario`).
THING = 7
#: Kinds, as the radar reports them: vehicle, person, cyclist, and things standing in the road.
ROAD_USERS = (4, 5, 6, THING)


@dataclass
class FairPlay:
    """How much of the truth the driver gets.

      fov_deg: width of view, the wide camera's [deg]
      reaction_s: how late everything is known [s]
      memory_s: how long something out of view is still kept in mind [s]
      reach_m: how far about the car anything is taken notice of [m]
      occlude: whether vehicles hide what is behind them
    """

    fov_deg: float = 120.0
    reaction_s: float = 0.5
    memory_s: float = 1.5
    reach_m: float = 160.0
    occlude: bool = True


@dataclass
class Known:
    """Road users as the driver knows them, in the car's frame (one entry each).

    ``ahead`` is from the front of the car (the radar's mount) to the nearest
    part of each, along the car's heading [m], negative behind; ``left`` its
    nearest part sideways, left-positive, from the car's own axis [m] (zero
    when it spans the axis); ``speed`` and ``cross`` its velocity along the
    car's heading and to its left [m/s]; ``kind`` 4 vehicle, 5 person,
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

    def __len__(self) -> int:
        return len(self.uid)

    def take(self, mask) -> "Known":
        return Known(**{k: v[mask] for k, v in self.__dict__.items()})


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
    if not parts:
        return None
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
        near = np.flatnonzero(dist < f.reach_m)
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
                targets = np.column_stack([x[near], z[near]])
                hidden = _hidden(e, targets, np.column_stack([x[cars], z[cars]]), axis,
                                 boxes["half_len"][cars], boxes["half_wid"][cars], own)
                near = near[~hidden]
        return {k: np.asarray(boxes[k])[near] for k in
                ("uid", "x", "z", "vx", "vz", "yaw", "half_len", "half_wid", "klass")}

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
        for t, snap in self._past:
            if t > now - f.reaction_s + 1e-6:
                break
            for j, uid in enumerate(snap["uid"]):
                seen_at[int(uid)] = (t, snap, j)
        if not seen_at:
            self.known = _empty()
            return self.known
        rows = []
        for uid, (t, snap, j) in seen_at.items():
            age = now - t
            rows.append((uid, snap["x"][j] + snap["vx"][j] * age, snap["z"][j] + snap["vz"][j] * age,
                         snap["vx"][j], snap["vz"][j], snap["yaw"][j], snap["half_len"][j], snap["half_wid"][j],
                         snap["klass"][j]))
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
                     half_len=hl, half_wid=hw, heading=heading)


__all__ = ["FairPlay", "Known", "ROAD_USERS", "THING", "TruthView", "boxes_of"]

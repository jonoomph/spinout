"""What the player's car can run into, and whether it has.

Nothing here pushes anything: a touch ends the drive.  (What lies in the road is not
here: striking it costs, but the drive goes on; see ``src.sim.debris``.)  The car is a box on
the ground; buildings, walls and other vehicles are boxes, and posts, trees and
people are upright cylinders.  Each has a height range, so a car passing under
a bridge does not hit the one crossing over it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from .sim import CYCLIST, PERSON, VEHICLE

# What a crash costs, in the same units as the cost of driving (one a second).
# Hitting a person is the worst thing that can happen.
CRASH_PENALTIES: Dict[str, float] = {
    "person": 1000.0,
    "cyclist": 1000.0,
    "vehicle": 400.0,
    "building": 300.0,
    "wall": 250.0,
    "tree": 250.0,
    "pole": 200.0,
    "sign": 100.0,
    "furniture": 60.0,
    # Any animal: the drive ends.  (Below property, above junk: see ``controllers/hazards.py``.)
    "animal": 200.0,
}

# What share of a crash's cost is charged, by whose doing it was (see :func:`crash_fault`).
FAULT_SHARE: Dict[str, float] = {"at_fault": 1.0, "shared": 0.6, "not_at_fault": 0.25}
MOVING_KINDS = ("vehicle", "person", "cyclist", "animal")
STILL_FOR_S = 1.0          # standing this long before being hit is no fault of the car's
THEIRS = 0.8               # ...nor is a side or rear hit in which they brought this share of the closing
SHARED = 0.5               # a hit in which they brought at least this much is shared
TOWARDS = 0.3              # m/s sideways towards them: the car was moving over into them


def crash_fault(kind: str, ego_pos, ego_vel, ego_yaw: float, ego_length: float, still_for: float,
                other_pos=None, other_vel=None) -> str:
    """Whose doing a crash was: ``"at_fault"``, ``"shared"`` or ``"not_at_fault"``.

    Only what leaves no doubt clears the car.  Anything that does not move is the car's doing.
    Struck while it had been standing for :data:`STILL_FOR_S` or more, it is not.  Otherwise
    it goes by who brought the two together: the closing speed along the line between them,
    from the car's motion and from theirs.  Theirs at least :data:`THEIRS` of it, on the car's
    side or rear, with the car not moving over towards them: not the car's doing.  Theirs at
    least :data:`SHARED`: shared.  Anything else (the car ran into them): the car's.
    """
    if kind not in MOVING_KINDS or other_pos is None or other_vel is None:
        return "at_fault"
    if still_for >= STILL_FOR_S:
        return "not_at_fault"
    d = np.array([other_pos[0] - ego_pos[0], other_pos[1] - ego_pos[1]], dtype=float)
    dist = float(np.hypot(*d))
    if dist < 1e-6:
        return "at_fault"
    u = d / dist
    ours = max(float(np.dot(ego_vel, u)), 0.0)
    theirs = max(-float(np.dot(other_vel, u)), 0.0)
    if ours + theirs < 0.2:
        return "at_fault"
    share = theirs / (ours + theirs)
    forward = np.array([math.sin(ego_yaw), math.cos(ego_yaw)])
    left = np.array([-forward[1], forward[0]])
    front = float(d @ forward) > 0.25 * ego_length                    # at the car's nose
    side = math.copysign(1.0, float(d @ left))
    towards = side * float(np.dot(ego_vel, left)) > TOWARDS
    if share >= THEIRS and not front and not towards:
        return "not_at_fault"
    if share >= SHARED:
        return "shared"
    return "at_fault"


# kind, radius [m], height [m] of what stands by the road
_SITES = {
    "lamp": ("pole", 0.13, 7.0),
    "tree": ("tree", 0.22, 3.0),
    "bench": ("furniture", 0.55, 0.9),
    "bin": ("furniture", 0.30, 1.0),
    "cone": ("furniture", 0.20, 0.72),
    "barrel": ("furniture", 0.27, 1.0),
    "power_pole": ("pole", 0.15, 11.0),
}
_ACTOR_KIND = {VEHICLE: "vehicle", PERSON: "person", CYCLIST: "cyclist"}
_ACTOR_HEIGHT = {VEHICLE: 1.4, PERSON: 1.6, CYCLIST: 1.7}


@dataclass
class Hit:
    """What was struck."""

    kind: str                       # a key of :data:`CRASH_PENALTIES`
    position: tuple                 # x, z of it
    speed: float                    # closing speed [m/s]
    uid: Optional[int] = None       # which vehicle or person, for traffic
    what: Optional[str] = None      # what it was, in words, when the kind does not say (an animal: "cow")


@dataclass
class Obstacles:
    """Everything fixed that a car can hit."""

    box: np.ndarray = field(default_factory=lambda: np.zeros((0, 7)))      # x z yaw half_len half_wid y0 y1
    post: np.ndarray = field(default_factory=lambda: np.zeros((0, 5)))     # x z radius y0 y1
    post_kind: list = field(default_factory=list)
    box_kind: list = field(default_factory=list)                           # "building" where left out

    @classmethod
    def of(cls, world=None, buildings: Optional[dict] = None) -> "Obstacles":
        """The buildings, signs, signal poles, lamps, trees and benches of ``world``."""
        boxes, posts, kinds, box_kinds = [], [], [], []
        if buildings is None and world is not None:
            buildings = world.buildings
        for b in (buildings or {}).get("instances", []):
            boxes.append((b.center[0], b.center[1], b.rotation, 0.5 * b.depth, 0.5 * b.width, b.base_height - 3.0, b.top))
            box_kinds.append("building")
        if world is not None:
            for row in getattr(world, "wall_boxes", ()):
                boxes.append(tuple(row))
                box_kinds.append("wall")
            for row in getattr(world, "parapet_boxes", ()):
                boxes.append(tuple(row))
                box_kinds.append("wall")
            for sign in world.furniture.signs:
                if getattr(sign, "overhead", False):
                    continue                      # high over the road; its posts are among the poles
                x, y, z = sign.position
                posts.append((x, z, 0.07, y - 0.5 * sign.size[1] - 3.5, y + 0.5 * sign.size[1]))
                kinds.append("sign")
            for x, y, z in world.furniture.poles:
                posts.append((x, z, 0.16, y - 0.5, y + 6.0))
                kinds.append("pole")
            for name, x, y, z in world.sites:
                kind, radius, height = _SITES[name]
                posts.append((x, z, radius, y - 0.5, y + height))
                kinds.append(kind)
        return cls(np.asarray(boxes, dtype=float).reshape(-1, 7), np.asarray(posts, dtype=float).reshape(-1, 5), kinds,
                   box_kinds)


def _box_hits(x, z, yaw, half_len, half_wid, bx, bz, byaw, bhl, bhw) -> np.ndarray:
    """Which of the boxes ``b`` overlap the box at ``x, z``: the separating-axis test."""
    dx, dz = bx - x, bz - z
    fa = (math.sin(yaw), math.cos(yaw))
    ra = (fa[1], -fa[0])
    fbx, fbz = np.sin(byaw), np.cos(byaw)
    rbx, rbz = fbz, -fbx
    hit = np.ones(len(bx), dtype=bool)
    for ax, az in (fa, ra):
        reach = half_len * abs(ax * fa[0] + az * fa[1]) + half_wid * abs(ax * ra[0] + az * ra[1]) \
            + bhl * np.abs(ax * fbx + az * fbz) + bhw * np.abs(ax * rbx + az * rbz)
        hit &= np.abs(dx * ax + dz * az) < reach
    for ax, az in ((fbx, fbz), (rbx, rbz)):
        reach = half_len * np.abs(ax * fa[0] + az * fa[1]) + half_wid * np.abs(ax * ra[0] + az * ra[1]) \
            + bhl * np.abs(ax * fbx + az * fbz) + bhw * np.abs(ax * rbx + az * rbz)
        hit &= np.abs(dx * ax + dz * az) < reach
    return hit


def find_hit(position, velocity, yaw: float, half_len: float, half_wid: float, bottom: float, height: float,
             obstacles: Optional[Obstacles] = None, traffic=None) -> Optional[Hit]:
    """The first thing a car is touching, or None.

    ``position`` is the middle of the car (x, y, z), ``bottom`` the height of
    its underside and ``height`` how tall it is.  People are looked for first,
    then vehicles, then what is fixed.
    """
    x, z = float(position[0]), float(position[2])
    top = bottom + height
    fx, fz = math.sin(yaw), math.cos(yaw)
    reach = math.hypot(half_len, half_wid)

    def posts_hit(px, pz, radius):
        dx, dz = px - x, pz - z
        along, across = dx * fx + dz * fz, dx * fz - dz * fx
        gap_a = np.maximum(np.abs(along) - half_len, 0.0)
        gap_b = np.maximum(np.abs(across) - half_wid, 0.0)
        return gap_a * gap_a + gap_b * gap_b < radius * radius

    if traffic is not None:
        b = traffic.boxes()
        if len(b["x"]):
            near = np.where((np.abs(b["x"] - x) < reach + 12.0) & (np.abs(b["z"] - z) < reach + 12.0))[0]
            if len(near):
                tall = np.array([_ACTOR_HEIGHT[int(k)] for k in b["klass"][near]])
                level = (b["y"][near] < top) & (b["y"][near] + tall > bottom + 0.1)
                hit = level & _box_hits(x, z, yaw, half_len, half_wid, b["x"][near], b["z"][near], b["yaw"][near],
                                        b["half_len"][near], b["half_wid"][near])
                if hit.any():
                    # A person before anything else.
                    order = sorted(near[hit], key=lambda i: int(b["klass"][i]) == VEHICLE)
                    i = int(order[0])
                    closing = math.hypot(velocity[0] - b["vx"][i], velocity[2] - b["vz"][i])
                    return Hit(_ACTOR_KIND[int(b["klass"][i])], (float(b["x"][i]), float(b["z"][i])), closing, int(b["uid"][i]))
    if obstacles is None:
        return None
    speed = math.hypot(velocity[0], velocity[2])
    post = obstacles.post
    if len(post):
        near = np.where((np.abs(post[:, 0] - x) < reach + 1.0) & (np.abs(post[:, 1] - z) < reach + 1.0)
                        & (post[:, 3] < top) & (post[:, 4] > bottom + 0.1))[0]
        if len(near):
            hit = near[posts_hit(post[near, 0], post[near, 1], post[near, 2])]
            if len(hit):
                i = int(hit[0])
                return Hit(obstacles.post_kind[i], (float(post[i, 0]), float(post[i, 1])), speed)
    box = obstacles.box
    if len(box):
        far = reach + np.hypot(box[:, 3], box[:, 4])
        near = np.where((np.abs(box[:, 0] - x) < far) & (np.abs(box[:, 1] - z) < far)
                        & (box[:, 5] < top) & (box[:, 6] > bottom + 0.1))[0]
        if len(near):
            hit = near[_box_hits(x, z, yaw, half_len, half_wid, *(box[near, k] for k in range(5)))]
            if len(hit):
                i = int(hit[0])
                kind = obstacles.box_kind[i] if i < len(obstacles.box_kind) else "building"
                return Hit(kind, (float(box[i, 0]), float(box[i, 1])), speed)
    return None


__all__ = ["CRASH_PENALTIES", "Hit", "Obstacles", "find_hit"]

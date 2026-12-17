"""The blind-spot monitor: the rear corner radars, as a Toyota's BSM reports them.

For each side, two flags (``BSM`` on the car's bus, read by openpilot as
``leftBlindspot`` and ``rightBlindspot``):

  adjacent     a vehicle or bicycle in the lane beside, from the mirrors back
               to a few metres behind the car
  approaching  one in that lane further back, closing fast enough to be there
               within a few seconds

Like the real radars it sees through the car's own blind angles, whatever
the cameras can see; it is worked out from where traffic really is.  The
driver checks it before a lane change (see ``overtake.py``), and openpilot
gets the same flags.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .fast import isin
from .carmodel import mount_pose
from .traffic.sim import CYCLIST, VEHICLE


@dataclass
class BlindSpotZone:
    """Where each side's radar looks.

      near / far: the lane beside, from this far over the car's side to this far out [m]
      mirrors: how far behind the front of the car the zone starts [m]
      behind: how far behind the back of the car it reaches [m]
      reach: how far back approaching traffic is looked for [m]
      warning: approaching traffic is flagged this long before it is beside [s]
    """

    near: float = 0.3
    far: float = 3.8
    mirrors: float = 1.5
    behind: float = 3.0
    reach: float = 60.0
    warning: float = 3.5


class BlindSpot(NamedTuple):
    left_adjacent: bool = False
    left_approaching: bool = False
    right_adjacent: bool = False
    right_approaching: bool = False

    @property
    def left(self) -> bool:
        return self.left_adjacent or self.left_approaching

    @property
    def right(self) -> bool:
        return self.right_adjacent or self.right_approaching


def blind_spot(env, zone: BlindSpotZone = BlindSpotZone()) -> BlindSpot:
    """What the blind-spot radars report now."""
    traffic = getattr(env, "traffic", None)
    car = getattr(env, "car", None)
    if traffic is None or car is None:
        return BlindSpot()
    boxes = traffic.boxes()
    mask = isin(boxes["klass"], (VEHICLE, CYCLIST))
    if not mask.any():
        return BlindSpot()
    position, velocity, yaw, length, width, _ = env._ego_box()
    _, forward, right, _ = mount_pose(car, "radar")
    fw = np.array([forward[0], forward[2]])
    fw /= max(float(np.linalg.norm(fw)), 1e-9)
    rt = np.array([right[0], right[2]])
    rt /= max(float(np.linalg.norm(rt)), 1e-9)
    rel = np.stack([boxes["x"][mask] - position[0], boxes["z"][mask] - position[2]], axis=1)
    along, left = rel @ fw, -(rel @ rt)
    heading = boxes["yaw"][mask] - yaw
    hl, hw = boxes["half_len"][mask], boxes["half_wid"][mask]
    sin, cos = np.abs(np.sin(heading)), np.abs(np.cos(heading))
    reach_along, reach_across = hl * cos + hw * sin, hl * sin + hw * cos
    closing = np.stack([boxes["vx"][mask], boxes["vz"][mask]], axis=1) @ fw - float(np.dot([velocity[0], velocity[2]], fw))

    half_len, half_wid = 0.5 * length, 0.5 * width
    gap = np.abs(left) - reach_across - half_wid                  # from the car's side to its near side
    beside = (gap > -zone.near) & (gap < zone.far)
    front, back = along + reach_along, along - reach_along
    start, end = half_len - zone.mirrors, -half_len - zone.behind
    adjacent = beside & (back < start) & (front > end)
    coming = beside & (front <= end) & (front > end - zone.reach) & (closing > 0.5) \
        & ((end - front) / np.maximum(closing, 1e-3) < zone.warning)
    on_left = left > 0.0
    return BlindSpot(bool(np.any(adjacent & on_left)), bool(np.any(coming & on_left)),
                     bool(np.any(adjacent & ~on_left)), bool(np.any(coming & ~on_left)))


__all__ = ["BlindSpot", "BlindSpotZone", "blind_spot"]

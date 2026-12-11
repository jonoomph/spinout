"""Rules and measurements of a junction: who stops, where, and signal timing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np

from .network import Junction, RoadNetwork

CROSSWALK_GAP = 0.6      # m from the corner to the crosswalk
CROSSWALK_WIDTH = 2.4    # m
STOP_LINE_GAP = 1.2      # m from the corner (or the crosswalk) to the stop line
STOP_LINE_WIDTH = 0.45   # m


@dataclass(frozen=True)
class SignalProgram:
    """Fixed-time signal: the through road and the side roads take turns.

    The colour shown is a function of time alone, so a run replays exactly.
    """

    major_green: float = 16.0
    minor_green: float = 10.0
    yellow: float = 3.5
    all_red: float = 1.5
    offset: float = 0.0

    @property
    def cycle(self) -> float:
        return self.major_green + self.minor_green + 2.0 * (self.yellow + self.all_red)

    def state(self, group: str, time: float) -> str:
        """Colour shown to ``group`` (``"major"`` or ``"minor"``) at ``time``."""
        t = (float(time) + self.offset) % self.cycle
        if group != "major":
            t = (t - (self.major_green + self.yellow + self.all_red)) % self.cycle
            green = self.minor_green
        else:
            green = self.major_green
        if t < green:
            return "green"
        if t < green + self.yellow:
            return "yellow"
        return "red"

    def state_fn(self, group: str) -> Callable[[float], str]:
        return lambda time: self.state(group, time)


def signal_program(junction: Junction) -> SignalProgram:
    """The junction's signal timing, drawn once from its seed."""
    if junction.signal is None:
        rng = np.random.default_rng(junction.seed + 77)
        junction.signal = SignalProgram(
            major_green=float(rng.uniform(12.0, 22.0)),
            minor_green=float(rng.uniform(8.0, 14.0)),
            yellow=float(rng.uniform(3.2, 4.0)),
            all_red=float(rng.uniform(1.0, 2.0)),
            offset=float(rng.uniform(0.0, 60.0)),
        )
    return junction.signal


def has_crosswalk(junction: Junction) -> bool:
    return junction.kind == "cross" and junction.control in ("signal", "all_way")


def line_back(junction: Junction) -> float:
    """Distance from the start of a junction's corner to the stop line."""
    if has_crosswalk(junction):
        return CROSSWALK_GAP + CROSSWALK_WIDTH + STOP_LINE_GAP
    return STOP_LINE_GAP


def mouth_half(network: RoadNetwork, junction: Junction) -> float:
    """Half the length of the major taken up by the side roads' mouths."""
    return max((network.edges[leg.edge].spec.half_road for leg in junction.legs), default=0.0)


@dataclass
class Approach:
    """One way into a junction.

      edge / direction: the road and the direction of travel (+1 with the edge)
      is_major: arriving on the through road
      corner_s: where the junction's corners begin
      line_s: station of the stop line
      control: ``None`` (drive through), ``"stop_sign"`` or ``"signal"``
      group: signal group, ``"major"`` or ``"minor"``
    """

    junction: Junction
    edge: int
    direction: int
    is_major: bool
    corner_s: float
    line_s: float
    control: Optional[str]
    group: str


def _control(junction: Junction, is_major: bool) -> Optional[str]:
    if junction.kind != "cross":
        return None
    if junction.control == "signal":
        return "signal"
    if junction.control == "all_way" or (junction.control == "stop" and not is_major):
        return "stop_sign"
    return None


def approaches(network: RoadNetwork, junction: Junction) -> List[Approach]:
    """Every way a vehicle can arrive at a cross junction."""
    found: List[Approach] = []
    if junction.kind != "cross":
        return found
    major = network.edges[junction.major]
    back = line_back(junction)
    reach = mouth_half(network, junction) + junction.corner_radius
    for direction in (1, -1):
        if direction < 0 and major.spec.one_way:
            continue
        corner = junction.major_s - direction * reach
        if not 0.0 < corner - direction * back < major.length:
            continue
        found.append(
            Approach(junction, major.id, direction, True, corner, corner - direction * back,
                     _control(junction, True), "major")
        )
    for leg in junction.legs:
        edge = network.edges[leg.edge]
        direction = -1 if leg.end == "start" else 1
        if direction < 0 and edge.spec.one_way:
            continue
        tip = 0.0 if leg.end == "start" else edge.length
        corner = tip - direction * junction.corner_radius
        found.append(
            Approach(junction, edge.id, direction, False, corner, corner - direction * back,
                     _control(junction, False), "minor")
        )
    return found


def approach_for(network: RoadNetwork, junction: Junction, edge_id: int, direction: int) -> Optional[Approach]:
    return next(
        (a for a in approaches(network, junction) if a.edge == edge_id and a.direction == direction),
        None,
    )


__all__ = [
    "Approach",
    "CROSSWALK_GAP",
    "CROSSWALK_WIDTH",
    "STOP_LINE_GAP",
    "STOP_LINE_WIDTH",
    "SignalProgram",
    "approach_for",
    "approaches",
    "has_crosswalk",
    "line_back",
    "mouth_half",
    "signal_program",
]

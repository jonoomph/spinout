"""Rules of the road that differ between countries.

Everything that depends on the country (which side traffic keeps to, what the
signs look like, the unit on speed signs) is read from a :class:`Convention`,
so another country is a new entry here plus a sign set, not a code change.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Convention:
    """One country's rules.

      name: short identifier
      drive_side: ``"right"`` or ``"left"``: the side of the road traffic keeps to
      sign_set: name of the sign set in :mod:`src.sim.signs.build`
      speed_unit: ``"mph"`` or ``"kmh"``, the unit posted on speed signs
      centre_line: colour name of the line dividing opposing traffic
      signal_far_side: whether signal heads hang on the far side of a junction
        (North America) or stand at the stop line (most of Europe)
      turn_on_red: whether the near-side turn may be made on red after stopping
    """

    name: str = "us"
    drive_side: str = "right"
    sign_set: str = "us"
    speed_unit: str = "mph"
    centre_line: str = "yellow"
    signal_far_side: bool = True
    turn_on_red: bool = True

    @property
    def side_sign(self) -> float:
        """Offset sign of the driving side: -1 is right of the centreline, +1 left.

        Offsets are measured to the left of a road's own direction.
        """
        return -1.0 if self.drive_side == "right" else 1.0

    def speed_to_mps(self, posted: float) -> float:
        return posted * (0.44704 if self.speed_unit == "mph" else 1.0 / 3.6)


US = Convention()
UK = Convention(
    name="uk", drive_side="left", sign_set="us", speed_unit="mph",
    centre_line="white", signal_far_side=False, turn_on_red=False,
)

CONVENTIONS = {c.name: c for c in (US, UK)}


def get_convention(name: str | None) -> Convention:
    return CONVENTIONS.get(name or "us", US)


__all__ = ["CONVENTIONS", "Convention", "UK", "US", "get_convention"]

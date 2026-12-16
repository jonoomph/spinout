"""Vehicles for traffic: a random specification from a seed, and its mesh.

    spec = random_vehicle_spec(42)              # or kind="semi", "motorcycle", ...
    model = build_vehicle(spec)                 # an ActorModel; a semi's has a .trailer
    model.posed(wheel_pose(model, spin=1.2))    # wheels turned

Cars reuse the body of ``src/sim/carmodel.py`` with their own proportions;
trucks, trailers, motorcycles and bicycles are put together here from boxes,
wedges and tubes.  Every model is in the actor's frame (x right, y up,
z forward, origin on the ground under the middle of its length).
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import carmodel
from ..carmodel import STYLES, BodyStyle, build_car_model
from .mesh import ActorModel, MeshBuilder, Part, Wheel, about, lamps_of, placed, rot_x, rot_y

RGB = Tuple[float, float, float]

CAR_KINDS = ("sedan", "coupe", "hatchback", "wagon", "crossover", "suv", "minivan", "pickup", "van")
TRUCK_KINDS = ("step_van", "box_truck", "semi")
VEHICLE_KINDS = CAR_KINDS + TRUCK_KINDS + ("motorcycle", "bicycle")

# Share of each kind on the road (bicycles are placed by the walkers' side, not from this mix).
VEHICLE_MIX: Dict[str, float] = {
    "sedan": 0.22, "crossover": 0.20, "suv": 0.14, "pickup": 0.14, "hatchback": 0.07, "coupe": 0.03,
    "wagon": 0.02, "minivan": 0.04, "van": 0.04, "step_van": 0.015, "box_truck": 0.03, "semi": 0.035,
    "motorcycle": 0.02,
}

# name, colour, share among cars
CAR_PAINTS = (
    ("white", (0.90, 0.90, 0.88), 0.24), ("black", (0.05, 0.05, 0.06), 0.19), ("grey", (0.36, 0.37, 0.39), 0.17),
    ("silver", (0.72, 0.74, 0.77), 0.12), ("blue", (0.13, 0.30, 0.58), 0.09), ("red", (0.70, 0.10, 0.08), 0.08),
    ("dark red", (0.42, 0.07, 0.09), 0.02), ("green", (0.12, 0.36, 0.26), 0.02), ("beige", (0.74, 0.68, 0.55), 0.02),
    ("brown", (0.33, 0.22, 0.14), 0.015), ("orange", (0.88, 0.42, 0.08), 0.01), ("yellow", (0.92, 0.78, 0.12), 0.01),
    ("teal", (0.10, 0.45, 0.48), 0.01), ("navy", (0.07, 0.11, 0.26), 0.015),
)
FLEET_PAINTS = (
    ("white", (0.92, 0.92, 0.90), 0.50), ("brown", (0.30, 0.19, 0.10), 0.07), ("yellow", (0.93, 0.76, 0.10), 0.08),
    ("blue", (0.10, 0.25, 0.60), 0.09), ("red", (0.72, 0.10, 0.08), 0.08), ("green", (0.10, 0.40, 0.22), 0.06),
    ("orange", (0.92, 0.45, 0.06), 0.05), ("silver", (0.70, 0.72, 0.74), 0.04), ("black", (0.07, 0.07, 0.08), 0.03),
)
BIKE_PAINTS = (
    ("black", (0.06, 0.06, 0.07), 0.3), ("red", (0.75, 0.08, 0.07), 0.18), ("blue", (0.10, 0.25, 0.65), 0.14),
    ("green", (0.20, 0.55, 0.15), 0.08), ("white", (0.90, 0.90, 0.88), 0.1), ("orange", (0.92, 0.42, 0.05), 0.07),
    ("yellow", (0.93, 0.80, 0.12), 0.05), ("silver", (0.70, 0.72, 0.75), 0.08),
)
HEADLIGHTS = {"halogen": (1.00, 0.93, 0.75), "led": (0.95, 0.97, 1.00), "hid": (0.84, 0.92, 1.00)}
# Headlamps as they are on the road: tint, brightness [lo, hi] and share.  An old halogen behind a
# yellowed lens is orange and dim; LEDs and HIDs are white to blue-white and the brightest.
_HEAD_LAMPS = (
    ((1.00, 0.78, 0.50), (0.45, 0.62), 0.05),     # yellowed lens
    ((1.00, 0.86, 0.62), (0.55, 0.75), 0.13),     # old halogen
    (HEADLIGHTS["halogen"], (0.68, 0.86), 0.32),
    (HEADLIGHTS["hid"], (0.86, 1.00), 0.12),
    (HEADLIGHTS["led"], (0.88, 1.00), 0.38),
)
RIMS = ((0.66, 0.67, 0.70), (0.80, 0.81, 0.83), (0.26, 0.27, 0.29), (0.09, 0.09, 0.10), (0.55, 0.52, 0.46))
DUST = (0.42, 0.38, 0.33)
DARK = (0.07, 0.07, 0.08)
CHASSIS = (0.11, 0.11, 0.12)
CHROME = (0.72, 0.73, 0.75)
TYRE = (0.06, 0.06, 0.065)
AMBER = (0.95, 0.55, 0.05)
RED = (0.75, 0.05, 0.04)
PLATE = (0.88, 0.88, 0.84)
WOOD = (0.72, 0.58, 0.38)
_SENTINEL = (1.0, 0.0, 1.0)

# length, width, height, wheelbase share, wheel radius, ground clearance [lo, hi each], density [kg/m3]
_CAR_DIMS = {
    "sedan": ((4.45, 5.10), (1.76, 1.90), (1.40, 1.50), (0.585, 0.61), (0.31, 0.35), (0.13, 0.16), 122.0),
    "coupe": ((4.20, 4.80), (1.78, 1.95), (1.24, 1.38), (0.57, 0.60), (0.32, 0.36), (0.10, 0.14), 135.0),
    "hatchback": ((3.70, 4.40), (1.66, 1.80), (1.42, 1.55), (0.60, 0.63), (0.29, 0.33), (0.13, 0.16), 118.0),
    "wagon": ((4.55, 4.95), (1.78, 1.88), (1.42, 1.52), (0.59, 0.61), (0.31, 0.34), (0.13, 0.17), 124.0),
    "crossover": ((4.30, 4.80), (1.80, 1.90), (1.58, 1.70), (0.59, 0.61), (0.34, 0.37), (0.17, 0.21), 122.0),
    "suv": ((4.75, 5.60), (1.90, 2.05), (1.72, 1.95), (0.57, 0.60), (0.37, 0.42), (0.20, 0.25), 130.0),
    "minivan": ((4.90, 5.20), (1.95, 2.00), (1.72, 1.80), (0.59, 0.61), (0.33, 0.36), (0.14, 0.17), 118.0),
    "pickup": ((5.30, 6.30), (1.90, 2.05), (1.78, 2.00), (0.60, 0.64), (0.38, 0.44), (0.21, 0.27), 112.0),
    "van": ((5.00, 6.90), (1.95, 2.05), (2.00, 2.75), (0.60, 0.64), (0.34, 0.38), (0.16, 0.20), 88.0),
}
_TAILS = {
    "suv": (("tall", 0.5), ("wide", 0.4), ("bar", 0.1)), "pickup": (("tall", 1.0),), "minivan": (("tall", 1.0),),
    "van": (("tall", 1.0),),
}
_TAILS_DEFAULT = (("wide", 0.6), ("bar", 0.3), ("tall", 0.1))


@dataclass(frozen=True)
class VehicleSpec:
    """Everything that makes one vehicle different from the next.

    ``length``, ``width`` and ``height`` are of the vehicle itself (a semi's
    tractor; its trailer has its own spec in ``trailer``).  ``opts`` holds
    what only its kind has: a car's body style, a truck's cab and cargo box, a
    motorcycle's type.  ``lights_out`` names lamps that do not work
    (``"head_left"``, ``"brake_right"``, ...; left is the vehicle's own left, -x).

    The lamps: ``headlight`` is the headlamps' tint and ``head_level`` how
    bright they are (0 to 1); ``tail_level`` is how bright the tail lamps are
    with the lights on, ``brake_level`` how bright they go under the brake,
    and ``tail_hue`` their red, from deep (0) to orange-red (1).
    """

    seed: int
    kind: str
    length: float
    width: float
    height: float
    wheelbase: float
    wheel_radius: float
    tyre_width: float
    clearance: float
    mass_kg: float
    paint: RGB
    paint_name: str
    rim: RGB = RIMS[0]
    glass: RGB = (0.10, 0.14, 0.18)
    headlight: RGB = HEADLIGHTS["halogen"]
    head_level: float = 0.8
    tail_level: float = 0.4
    brake_level: float = 0.95
    tail_hue: float = 0.3
    dirt: float = 0.0
    accessories: Tuple[str, ...] = ()
    lights_out: Tuple[str, ...] = ()
    opts: Dict[str, object] = field(default_factory=dict)
    trailer: Optional["VehicleSpec"] = None

    @property
    def overall_length(self) -> float:
        """Nose to tail with any trailer coupled [m]."""
        return float(self.opts.get("overall_length", self.length))


# -- random specifications ------------------------------------------------------


def _rng(seed: int, tag: str) -> np.random.Generator:
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, zlib.crc32(tag.encode())])


def _u(rng, lo: float, hi: float) -> float:
    return float(rng.uniform(lo, hi))


def _pick(rng, options):
    """One of ``(value, weight)`` pairs."""
    weights = np.array([w for _, w in options], dtype=float)
    return options[int(rng.choice(len(options), p=weights / weights.sum()))][0]


def _paint(rng, table) -> Tuple[str, RGB]:
    weights = np.array([w for _, _, w in table], dtype=float)
    name, colour, _ = table[int(rng.choice(len(table), p=weights / weights.sum()))]
    # A different shade of the same colour on every car.
    gain = _u(rng, 0.86, 1.12)
    tint = rng.normal(0.0, 0.018, 3)
    return name, tuple(float(np.clip(c * gain + t, 0.02, 0.97)) for c, t in zip(colour, tint))


def random_lamps(rng, player: bool = False) -> Dict[str, object]:
    """A vehicle's lamps: their tint, how bright each kind is, and which do not work.

    One vehicle in twenty has a headlamp out and one in a hundred both; one in
    twenty has a brake lamp out and one in seventy all of them.  The tail
    lamps themselves always work.  ``player`` is the car being driven: it may
    have one headlamp out (one in twenty), never both, and its brake lamps work.
    """
    tint, (lo, hi), _ = _HEAD_LAMPS[int(rng.choice(len(_HEAD_LAMPS), p=_lamp_shares()))]
    shade = rng.normal(0.0, 0.015, 3)
    out = []
    side = "left" if rng.random() < 0.5 else "right"
    roll = rng.random()
    if roll < 0.05:
        out.append(f"head_{side}")
    elif roll < 0.06 and not player:
        out += ["head_left", "head_right"]
    roll = rng.random()
    if not player and roll < 0.05:
        out.append(f"brake_{side}" if rng.random() < 0.5 else f"brake_{'right' if side == 'left' else 'left'}")
    elif not player and roll < 0.065:
        out += ["brake_left", "brake_right"]
    return {
        "headlight": tuple(float(np.clip(c + t, 0.0, 1.0)) for c, t in zip(tint, shade)),
        "head_level": _u(rng, lo, hi),
        "tail_level": _u(rng, 0.22, 0.55),
        "brake_level": _u(rng, 0.82, 1.0),
        "tail_hue": _u(rng, 0.0, 1.0),
        "lights_out": tuple(out),
    }


def _lamp_shares() -> np.ndarray:
    weights = np.array([w for _, _, w in _HEAD_LAMPS], dtype=float)
    return weights / weights.sum()


def _common(rng, fleet: bool = False) -> Dict[str, object]:
    """The knobs every motor vehicle has."""
    dirt = float(np.clip(rng.beta(1.3, 5.0) * (1.4 if fleet else 1.0), 0.0, 1.0))
    tint = 0.35 if rng.random() < 0.25 else _u(rng, 0.8, 1.2)
    return {
        "rim": RIMS[int(rng.integers(len(RIMS)))],
        "glass": tuple(float(c * tint) for c in (0.10, 0.14, 0.18)),
        "dirt": dirt,
        **random_lamps(rng),
    }


def _car_style(kind: str, height: float, rng) -> BodyStyle:
    """The body shape of ``kind`` with its own proportions and lights."""
    base = STYLES[kind]
    scale = min(1.0, 2.0 / height) if kind == "van" else 1.0
    hood_front = (base.hood_front + _u(rng, -0.03, 0.03)) * scale
    hood_rear = max(hood_front + 0.05 * scale, (base.hood_rear + _u(rng, -0.02, 0.03)) * scale)
    t_cowl = base.t_cowl + _u(rng, -0.02, 0.02)
    t_ws = max(t_cowl + 0.09, base.t_ws + _u(rng, -0.02, 0.02))
    pillars = base.pillars
    t_roof_end = base.t_roof_end
    if kind == "pickup":
        cab = _pick(rng, (("crew", 0.6), ("extended", 0.25), ("regular", 0.15)))
        t_roof_end = {"crew": 0.52, "extended": 0.47, "regular": 0.42}[cab] + _u(rng, -0.01, 0.01)
        pillars = () if cab == "regular" else pillars
    else:
        t_roof_end = float(np.clip(t_roof_end + _u(rng, -0.03, 0.02), t_ws + 0.15, 0.98))
    t_deck = float(np.clip(base.t_deck + (t_roof_end - base.t_roof_end) + _u(rng, -0.015, 0.015), t_roof_end + 0.02, 0.995))
    deck_h = (base.deck_h + _u(rng, -0.03, 0.03)) * scale
    tail_h = min(deck_h, (base.tail_h + _u(rng, -0.03, 0.03)) * scale)
    return replace(
        base, hood_front=hood_front, hood_rear=hood_rear, t_cowl=t_cowl, t_ws=t_ws, t_roof_end=t_roof_end,
        t_deck=t_deck, deck_h=deck_h, tail_h=tail_h, tumble=base.tumble + _u(rng, -0.02, 0.03), pillars=pillars,
        lamp_w=_u(rng, 0.30, 0.62), lamp_h=_u(rng, 0.06, 0.16), tail=_pick(rng, _TAILS.get(kind, _TAILS_DEFAULT)),
    )


def _car_spec(seed: int, kind: str) -> VehicleSpec:
    rng = _rng(seed, kind)
    (l0, l1), (w0, w1), (h0, h1), (b0, b1), (r0, r1), (c0, c1), density = _CAR_DIMS[kind]
    size = float(rng.random())            # small cars are small all round
    length = l0 + (l1 - l0) * float(np.clip(size + rng.normal(0.0, 0.15), 0.0, 1.0))
    width = w0 + (w1 - w0) * float(np.clip(size + rng.normal(0.0, 0.2), 0.0, 1.0))
    height = _u(rng, h0, h1)
    radius = r0 + (r1 - r0) * float(np.clip(size + rng.normal(0.0, 0.25), 0.0, 1.0))
    common = _common(rng, fleet=kind == "van")
    name, paint = _paint(rng, FLEET_PAINTS if kind == "van" else CAR_PAINTS)

    extras: List[str] = []
    chance = rng.random
    if kind in ("wagon", "crossover", "suv", "minivan", "hatchback") and chance() < 0.25:
        extras.append("roof_rack")
        if chance() < 0.3:
            extras.append("roof_box")
    if kind in ("coupe", "sedan", "hatchback") and chance() < (0.35 if kind == "coupe" else 0.08):
        extras.append("spoiler")
    if kind in ("pickup", "van") and chance() < 0.18:
        extras.append("ladder_rack")
    if kind in ("sedan", "minivan") and chance() < 0.02:
        extras.append("taxi")
        name, paint = "yellow", (0.93, 0.74, 0.08)
    elif kind in ("sedan", "suv", "crossover") and chance() < 0.006:
        extras.append("police")
        name, paint = "black", (0.06, 0.06, 0.07)
    elif kind in ("pickup", "van") and chance() < 0.05:
        extras.append("beacon")

    load = _u(rng, 0.0, 600.0) if kind in ("pickup", "van") else _u(rng, 60.0, 350.0)
    return VehicleSpec(
        seed=seed, kind=kind, length=length, width=width, height=height, wheelbase=length * _u(rng, b0, b1),
        wheel_radius=radius, tyre_width=_u(rng, 0.19, 0.25) + 0.25 * (radius - 0.3), clearance=_u(rng, c0, c1),
        mass_kg=length * width * height * density * _u(rng, 0.92, 1.12) + load, paint=paint, paint_name=name,
        accessories=tuple(extras), opts={"style": _car_style(kind, height, rng)}, **common,
    )


def _decal(rng) -> Dict[str, object]:
    """What is painted on the side of a cargo box."""
    _, colour = _paint(rng, FLEET_PAINTS[1:])
    return {"decal": _pick(rng, (("none", 0.35), ("stripe", 0.25), ("block", 0.25), ("skirt", 0.15))),
            "decal_colour": colour, "decal_at": _u(rng, 0.25, 0.7), "door": _pick(rng, (("roll", 0.6), ("swing", 0.4)))}


def _box_truck_spec(seed: int) -> VehicleSpec:
    rng = _rng(seed, "box_truck")
    size = float(rng.random())                  # 0 a small delivery truck, 1 a big straight truck
    cab = _pick(rng, (("conventional", 0.7), ("cabover", 0.3)))
    hood = _u(rng, 1.05, 1.45) if cab == "conventional" else 0.0
    cab_len = _u(rng, 1.5, 1.9)
    box_len = 3.0 + 5.0 * size + _u(rng, -0.3, 0.3)
    width = 2.1 + 0.45 * size
    height = 2.8 + 1.1 * size + _u(rng, -0.1, 0.1)
    length = (0.2 if cab == "conventional" else 0.12) + hood + cab_len + 0.12 + box_len
    name, paint = _paint(rng, FLEET_PAINTS)
    cargo_name, cargo = (name, paint) if rng.random() < 0.45 else _paint(rng, FLEET_PAINTS[:1] + FLEET_PAINTS[7:])
    axles = 3 if size > 0.85 and rng.random() < 0.5 else 2
    empty = 2800.0 + 5200.0 * size
    return VehicleSpec(
        seed=seed, kind="box_truck", length=length, width=width, height=height, wheelbase=0.0,
        wheel_radius=0.36 + 0.14 * size, tyre_width=0.22 + 0.07 * size, clearance=0.3 + 0.15 * size,
        mass_kg=empty + _u(rng, 0.0, 1.0) ** 2 * (2500.0 + 9000.0 * size), paint=paint, paint_name=name,
        opts={"size": size, "cab": cab, "hood": hood, "cab_len": cab_len, "box_len": box_len, "axles": axles,
              "cab_roof": min(height - 0.25, _u(rng, 2.05, 2.25) + 0.45 * size), "cargo": cargo,
              "cargo_name": cargo_name, "chrome": rng.random() < 0.3, **_decal(rng)},
        **_common(rng, fleet=True),
    )


def _step_van_spec(seed: int) -> VehicleSpec:
    rng = _rng(seed, "step_van")
    length = _u(rng, 6.0, 8.6)
    name, paint = _paint(rng, FLEET_PAINTS)
    return VehicleSpec(
        seed=seed, kind="step_van", length=length, width=_u(rng, 2.1, 2.4), height=_u(rng, 2.6, 3.1), wheelbase=0.0,
        wheel_radius=_u(rng, 0.37, 0.42), tyre_width=0.24, clearance=0.32,
        mass_kg=3200.0 + 450.0 * (length - 6.0) + _u(rng, 0.0, 2500.0), paint=paint, paint_name=name,
        opts={"cargo": paint, **_decal(rng)}, **_common(rng, fleet=True),
    )


def _trailer_spec(seed: int, rng) -> VehicleSpec:
    kind = _pick(rng, (("dry_van", 0.55), ("reefer", 0.13), ("flatbed", 0.17), ("tanker", 0.15)))
    name, paint = _paint(rng, FLEET_PAINTS[:1] + FLEET_PAINTS[7:] if rng.random() < 0.7 else FLEET_PAINTS)
    opts: Dict[str, object] = {"type": kind, "slide": _u(rng, 1.5, 3.2), "skirts": rng.random() < 0.3, **_decal(rng)}
    if kind in ("dry_van", "reefer"):
        length = 8.5 if rng.random() < 0.1 else float(rng.choice([14.6, 16.15], p=[0.25, 0.75]))
        height, empty, load = _u(rng, 4.0, 4.15), 6200.0 + (1400.0 if kind == "reefer" else 0.0), 20000.0
        if kind == "reefer":
            name, paint = "white", (0.93, 0.93, 0.92)
    elif kind == "flatbed":
        length, height, empty, load = 14.6, 1.45, 5200.0, 21000.0
        opts["load"] = _pick(rng, (("none", 0.2), ("lumber", 0.25), ("crates", 0.2), ("pipes", 0.15), ("tarp", 0.2)))
        opts["load_seed"] = int(rng.integers(1 << 30))
    else:
        length, height, empty, load = _u(rng, 12.4, 13.6), 3.75, 5500.0, 24000.0
        if rng.random() < 0.6:
            name, paint = "silver", (0.74, 0.75, 0.77)
    opts["cargo"] = paint
    return VehicleSpec(
        seed=seed, kind="trailer", length=length, width=2.6, height=height, wheelbase=0.0, wheel_radius=0.52,
        tyre_width=0.3, clearance=0.4, mass_kg=empty + _u(rng, 0.0, 1.0) * load, paint=paint, paint_name=name,
        dirt=float(np.clip(rng.beta(1.5, 4.0), 0.0, 1.0)), opts=opts,
    )


def _semi_spec(seed: int) -> VehicleSpec:
    rng = _rng(seed, "semi")
    cab = _pick(rng, (("conventional", 0.85), ("cabover", 0.15)))
    sleeper = _u(rng, 1.2, 2.2) if rng.random() < 0.6 else 0.0
    axles = 3 if rng.random() < 0.9 else 2
    hood = _u(rng, 1.9, 2.5) if cab == "conventional" else 0.0
    cab_len = _u(rng, 1.6, 1.9)
    frame = (_u(rng, 3.4, 3.8) if axles == 3 else _u(rng, 2.5, 2.8)) + (0.0 if sleeper else 0.3)
    length = (0.2 if cab == "conventional" else 0.12) + hood + cab_len + sleeper + frame
    name, paint = _paint(rng, CAR_PAINTS if rng.random() < 0.5 else FLEET_PAINTS)
    trailer = None if rng.random() < 0.07 else _trailer_spec(seed, rng)
    cab_roof = _u(rng, 2.9, 3.1)
    opts = {"cab": cab, "hood": hood, "cab_len": cab_len, "sleeper": sleeper, "axles": axles, "frame": frame,
            "cab_roof": cab_roof, "sleeper_roof": _u(rng, 3.3, 3.9), "fairing": rng.random() < 0.65,
            "stacks": int(rng.choice([0, 1, 2], p=[0.2, 0.3, 0.5])), "chrome": rng.random() < 0.6,
            "hood_y": _u(rng, 1.75, 2.05)}
    fifth = -0.5 * length + (1.5 if axles == 3 else 0.9) + 0.15
    opts["overall_length"] = length if trailer is None else 0.5 * length - fifth + trailer.length - 0.95
    return VehicleSpec(
        seed=seed, kind="semi", length=length, width=2.5, height=opts["sleeper_roof"] if sleeper else cab_roof,
        wheelbase=0.0, wheel_radius=0.52, tyre_width=0.3, clearance=0.4,
        mass_kg=7000.0 + 600.0 * sleeper + (800.0 if axles == 3 else 0.0), paint=paint, paint_name=name, opts=opts,
        trailer=trailer, **_common(rng, fleet=True),
    )


def _motorcycle_spec(seed: int) -> VehicleSpec:
    rng = _rng(seed, "motorcycle")
    style = _pick(rng, (("standard", 0.3), ("sport", 0.25), ("cruiser", 0.3), ("scooter", 0.15)))
    wb = {"standard": (1.42, 1.50), "sport": (1.38, 1.45), "cruiser": (1.60, 1.72), "scooter": (1.25, 1.40)}[style]
    radius = _u(rng, 0.20, 0.26) if style == "scooter" else _u(rng, 0.30, 0.34)
    wheelbase = _u(rng, *wb)
    name, paint = _paint(rng, BIKE_PAINTS)
    mass = {"standard": (170, 230), "sport": (165, 210), "cruiser": (240, 360), "scooter": (95, 160)}[style]
    common = _common(rng)
    common["lights_out"] = tuple(n for n in common["lights_out"] if n.endswith("left"))
    return VehicleSpec(
        seed=seed, kind="motorcycle", length=wheelbase + 2.0 * radius + 0.1, width=0.8, height=1.15,
        wheelbase=wheelbase, wheel_radius=radius, tyre_width=_u(rng, 0.11, 0.13), clearance=0.15,
        mass_kg=_u(rng, *mass), paint=paint, paint_name=name,
        opts={"style": style, "rear_tyre": _u(rng, 0.15, 0.20), "chrome": style == "cruiser" or rng.random() < 0.3,
              "passenger": rng.random() < 0.1},
        **common,
    )


def _bicycle_spec(seed: int, rider_height: Optional[float] = None) -> VehicleSpec:
    rng = _rng(seed, "bicycle")
    if rider_height is None:
        rider_height = float(np.clip(rng.normal(1.72, 0.09), 1.5, 1.98)) if rng.random() < 0.88 else _u(rng, 1.05, 1.45)
    kid = rider_height < 1.5
    style = "kids" if kid else _pick(rng, (("city", 0.35), ("mountain", 0.35), ("road", 0.3)))
    scale = rider_height / 1.75
    radius = float(np.clip(0.34 * scale ** 1.6, 0.18, 0.30)) if kid else {"city": 0.34, "mountain": 0.35, "road": 0.34}[style]
    wheelbase = (1.02 + (0.08 if style != "road" else 0.0)) * (scale if kid else 0.5 + 0.5 * scale) + _u(rng, -0.02, 0.03)
    name, paint = _paint(rng, BIKE_PAINTS)
    extras = []
    if style == "city":
        extras += [e for e, p in (("basket", 0.35), ("rack", 0.5), ("step_through", 0.45)) if rng.random() < p]
    if rng.random() < 0.4:
        extras.append("lights")
    return VehicleSpec(
        seed=seed, kind="bicycle", length=wheelbase + 2.0 * radius, width=0.6, height=1.0, wheelbase=wheelbase,
        wheel_radius=radius, tyre_width={"road": 0.028, "mountain": 0.058, "city": 0.04, "kids": 0.045}[style],
        clearance=0.25, mass_kg=_u(rng, 8.0, 17.0), paint=paint, paint_name=name, accessories=tuple(extras),
        opts={"style": style, "rider_height": rider_height}, dirt=float(rng.beta(1.3, 5.0)),
    )


def random_vehicle_spec(seed: int, kind: Optional[str] = None, **kwargs) -> VehicleSpec:
    """The vehicle of ``seed``: always the same one for the same seed and kind.

    With no ``kind`` it is drawn from :data:`VEHICLE_MIX`.  A bicycle takes
    ``rider_height`` to be sized for its rider.
    """
    if kind is None:
        kinds = list(VEHICLE_MIX)
        weights = np.array([VEHICLE_MIX[k] for k in kinds])
        kind = kinds[int(_rng(seed, "kind").choice(len(kinds), p=weights / weights.sum()))]
    if kind in _CAR_DIMS:
        return _car_spec(seed, kind)
    makers = {"box_truck": _box_truck_spec, "step_van": _step_van_spec, "semi": _semi_spec,
              "motorcycle": _motorcycle_spec, "bicycle": _bicycle_spec}
    if kind not in makers:
        raise ValueError(f"unknown vehicle kind {kind!r}; choose from {VEHICLE_KINDS}")
    return makers[kind](seed, **kwargs)


# -- shared pieces --------------------------------------------------------------


def _dusty(colour: Sequence[float], dirt: float, most: float = 0.45) -> RGB:
    k = most * dirt
    return tuple(float(c + (d - c) * k) for c, d in zip(colour[:3], DUST))


_CAR_COLOURS = (
    (_SENTINEL, Part.PAINT), (carmodel.GLASS, Part.GLASS), (carmodel.DARK, Part.TRIM), (carmodel.TRIM, Part.TRIM),
    (carmodel.HEADLIGHT, Part.HEADLIGHT), (carmodel.TAILLIGHT, Part.TAILLIGHT), (carmodel.PLATE, Part.PLATE),
    (carmodel.TYRE, Part.TYRE), (carmodel.RIM, Part.RIM), (carmodel.SENSOR, Part.TRIM),
)


def _parts_by_colour(triangles: np.ndarray) -> np.ndarray:
    """Which part each vertex of a ``carmodel`` mesh is, from the colour it was given."""
    parts = np.full(len(triangles), int(Part.TRIM), dtype=int)
    for colour, part in _CAR_COLOURS:
        parts[np.all(np.abs(triangles[:, 6:9] - np.asarray(colour[:3], dtype="f4")) < 1e-4, axis=1)] = int(part)
    return parts


class _Assembly:
    """A mesh being put together, with its wheels and their bones."""

    def __init__(self, spec: VehicleSpec):
        self.spec = spec
        self.mesh = MeshBuilder()
        self.names: List[str] = ["body"]
        self.wheels: List[Wheel] = []
        self.anchors: Dict[str, np.ndarray] = {}
        self.rig: Dict[str, object] = {}

    def bone(self, name: str) -> int:
        self.names.append(name)
        return len(self.names) - 1

    def wheel(self, name: str, hub, radius: float, width: float, steers: bool = False, triangles=None) -> None:
        bone = self.bone(name)
        tris = carmodel._wheel_mesh(radius, width) if triangles is None else triangles
        parts = _parts_by_colour(tris)
        tris = tris.copy()
        tris[parts == int(Part.RIM), 6:9] = _dusty(self.spec.rim, self.spec.dirt, 0.6)
        self.mesh.add(tris, parts, bone=bone, offset=hub)
        self.wheels.append(Wheel(bone, tuple(float(v) for v in hub), float(radius), steers))

    def axle(self, name: str, z: float, radius: float, width: float, half_track: float, steers: bool = False) -> None:
        for side, tag in ((-1.0, "l"), (1.0, "r")):
            self.wheel(f"wheel_{name}{tag}", (side * half_track, radius, z), radius, width, steers)

    def model(self, kind: str, trailer: Optional[ActorModel] = None) -> ActorModel:
        triangles, parts, bones = self.mesh.arrays()
        return ActorModel(
            kind=kind, triangles=triangles, parts=parts, bones=bones, bone_names=tuple(self.names),
            wheels=tuple(self.wheels), lamps=lamps_of(triangles, parts), anchors=self.anchors, trailer=trailer,
            rig=self.rig, spec=self.spec,
        )


def _rear_card(m: MeshBuilder, z: float, x0, x1, y0, y1) -> None:
    m.card([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], (0.0, 0.0, -1.0))


def _front_card(m: MeshBuilder, z: float, x0, x1, y0, y1) -> None:
    m.card([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], (0.0, 0.0, 1.0))


def _side_card(m: MeshBuilder, x: float, corners_zy: Sequence[Tuple[float, float]]) -> None:
    m.card([(x, y, z) for z, y in corners_zy], (math.copysign(1.0, x), 0.0, 0.0))


# -- cars -----------------------------------------------------------------------


def _build_car(spec: VehicleSpec) -> ActorModel:
    style: BodyStyle = spec.opts["style"]
    length, width, height = spec.length, spec.width, spec.height
    front_z = 0.5 * length - style.front_overhang * (length - spec.wheelbase)
    rear_z = front_z - spec.wheelbase
    half_track = 0.5 * width - 0.5 * spec.tyre_width - 0.03
    wheels = [SimpleNamespace(is_front=z == front_z, rel_pos=np.array([side * half_track, spec.wheel_radius, z]),
                              radius=spec.wheel_radius)
              for z in (front_z, rear_z) for side in (-1.0, 1.0)]
    car = SimpleNamespace(
        dimensions={"length": length, "width": width, "height": height}, cg_height_m=0.0,
        ground_clearance=spec.clearance, wheels=wheels, tire_width=spec.tyre_width, body_style=style,
        paint=_SENTINEL, model_name="traffic",
    )
    body = build_car_model(car)
    tris = body.triangles.copy()
    parts = _parts_by_colour(tris)
    paint = _dusty(spec.paint, spec.dirt)
    for part, colour in ((Part.PAINT, paint), (Part.GLASS, spec.glass), (Part.HEADLIGHT, spec.headlight)):
        tris[parts == int(part), 6:9] = colour

    a = _Assembly(spec)
    m = a.mesh
    m.add(tris, parts, bone=0)
    a.axle("f", front_z, spec.wheel_radius, spec.tyre_width, half_track, steers=True)
    a.axle("r", rear_z, spec.wheel_radius, spec.tyre_width, half_track)

    # Things on the roof and the tail.
    roof_a = 0.5 * length - style.t_ws * length - 0.12
    roof_b = 0.5 * length - style.t_roof_end * length + 0.12
    roof_w = 0.5 * width - 0.03 - style.tumble - 0.04
    roof_y = height + 0.03
    extras = set(spec.accessories)
    if "roof_rack" in extras:
        m.use(Part.TRIM, DARK)
        for share in (0.25, 0.8):
            z = roof_a + share * (roof_b - roof_a)
            m.span(-roof_w - 0.05, roof_w + 0.05, roof_y + 0.05, roof_y + 0.08, z - 0.03, z + 0.03)
            for side in (-1.0, 1.0):
                m.span(side * roof_w - 0.03, side * roof_w + 0.03, roof_y - 0.02, roof_y + 0.05, z - 0.03, z + 0.03)
        if "roof_box" in extras:
            mid, half = 0.5 * (roof_a + roof_b) - 0.1, min(1.0, 0.45 * (roof_a - roof_b))
            m.use(Part.ACCESSORY, (0.10, 0.10, 0.11) if spec.seed % 3 else (0.80, 0.80, 0.79))
            m.wedge([(mid + half, roof_y + 0.13), (mid + 0.6 * half, roof_y + 0.40), (mid - half, roof_y + 0.42),
                     (mid - half, roof_y + 0.09), (mid + half, roof_y + 0.09)], [0.30, 0.40, 0.40, 0.40, 0.30])
    if "taxi" in extras:
        z = roof_a - 0.35
        m.use(Part.INDICATOR, (0.96, 0.90, 0.55)).span(-0.2, 0.2, roof_y, roof_y + 0.14, z - 0.07, z + 0.07)
    if "police" in extras or "beacon" in extras:
        z = roof_a - 0.3 if spec.kind != "pickup" else 0.5 * (roof_a + roof_b)
        left, right = ((0.85, 0.08, 0.06), (0.10, 0.20, 0.85)) if "police" in extras else (AMBER, AMBER)
        m.use(Part.INDICATOR, left).span(-0.75 * roof_w, 0.0, roof_y + 0.02, roof_y + 0.12, z - 0.12, z + 0.12)
        m.use(Part.INDICATOR, right).span(0.0, 0.75 * roof_w, roof_y + 0.02, roof_y + 0.12, z - 0.12, z + 0.12)
    if "police" in extras:
        # White doors on a dark car.
        z0, z1 = 0.5 * length - (style.t_cowl + 0.03) * length, 0.5 * length - (style.t_roof_end - 0.02) * length
        belt = (style.hood_rear - 0.05) * height
        m.use(Part.DECAL, (0.90, 0.90, 0.88))
        for side in (-1.0, 1.0):
            _side_card(m, side * (0.5 * width + 0.004), [(z0, 0.42 * height), (z1, 0.42 * height), (z1, belt), (z0, belt)])
    if "spoiler" in extras:
        z = -0.5 * length + 0.12
        y = style.tail_h * height + (0.16 if spec.kind != "hatchback" else (1.0 - style.tail_h) * height * 0.9)
        m.use(Part.PAINT, paint).span(-0.42 * width, 0.42 * width, y, y + 0.03, z - 0.09, z + 0.09)
        for side in (-1.0, 1.0):
            m.span(side * 0.33 * width - 0.02, side * 0.33 * width + 0.02, y - 0.17, y, z - 0.05, z + 0.05)
    if "ladder_rack" in extras:
        z1 = roof_a if spec.kind == "van" else roof_b - 0.25
        z0 = roof_b + 0.3 if spec.kind == "van" else -0.5 * length + 0.25
        top = height + 0.22
        foot = height if spec.kind == "van" else style.tail_h * height
        half = 0.5 * width - 0.14
        m.use(Part.CHROME, (0.45, 0.46, 0.48))
        for z in (z0, z1):
            base = foot if (spec.kind == "van" or z == z0) else height
            m.span(-half, half, top - 0.04, top, z - 0.025, z + 0.025)
            for side in (-1.0, 1.0):
                m.span(side * half - 0.025, side * half + 0.025, base - 0.02, top, z - 0.025, z + 0.025)
        for side in (-1.0, 1.0):
            m.span(side * half - 0.025, side * half + 0.025, top - 0.04, top, z0, z1)
        m.use(Part.ACCESSORY, (0.80, 0.62, 0.15))
        for x in (-0.25, 0.05):
            m.span(x, x + 0.04, top, top + 0.07, z0 - 0.2, z1 + 0.3)
        for z in np.arange(z0, z1 + 0.3, 0.33):
            m.span(-0.25, 0.09, top + 0.02, top + 0.05, z - 0.015, z + 0.015)
    return a.model(spec.kind)


# -- trucks ---------------------------------------------------------------------


def _cab(a: _Assembly, front: float, cab_w: float, kind: str, hood: float, cab_len: float, floor: float,
         hood_y: float, roof: float, paint: RGB, chrome: bool) -> float:
    """A truck cab with its nose at ``front``; returns where its back wall is."""
    spec, m = a.spec, a.mesh
    half = 0.5 * cab_w
    bright = CHROME if chrome else (0.14, 0.14, 0.15)
    if kind == "conventional":
        nose = front - 0.12
        cowl = nose - hood
        back = cowl - cab_len
        rake = min(0.55, 0.45 * (roof - hood_y))
        m.use(Part.CHROME if chrome else Part.TRIM, bright).span(-half - 0.02, half + 0.02, floor - 0.28, floor + 0.08, front - 0.2, front)
        m.use(Part.PAINT, paint)
        m.wedge([(nose, floor), (nose, hood_y - 0.16), (nose - 0.28, hood_y), (cowl, hood_y + 0.06), (cowl, floor)],
                [0.84 * half, 0.84 * half, 0.86 * half, 0.97 * half, 0.97 * half])
        m.prism([(cowl, floor), (cowl, hood_y + 0.06), (cowl - rake, roof), (back, roof), (back, floor)], -half, half)
        m.use(Part.CHROME if chrome else Part.TRIM, bright)
        _front_card(m, nose + 0.006, -0.5 * half, 0.5 * half, floor + 0.12, hood_y - 0.22)
        m.use(Part.HEADLIGHT, spec.headlight)
        for side in (-1.0, 1.0):
            _front_card(m, nose + 0.006, side * 0.56 * half, side * 0.82 * half, hood_y - 0.52, hood_y - 0.30)
        screen_a, screen_b = np.array([hood_y + 0.06, cowl]), np.array([roof, cowl - rake])
        out = np.array([0.0, rake, roof - hood_y - 0.06])
        out /= np.linalg.norm(out)
        glass_from = cowl - 0.45 * rake
    else:
        back = front - cab_len
        belt = floor + 0.42 * (roof - floor)
        lean = 0.14
        m.use(Part.CHROME if chrome else Part.TRIM, bright).span(-half - 0.02, half + 0.02, floor - 0.28, floor + 0.06, front - 0.12, front + 0.06)
        m.use(Part.PAINT, paint)
        m.prism([(front, floor), (front, belt), (front - lean, roof), (back, roof), (back, floor)], -half, half)
        m.use(Part.TRIM, (0.14, 0.14, 0.15))
        _front_card(m, front + 0.006, -0.6 * half, 0.6 * half, floor + 0.32, belt - 0.2)
        m.use(Part.HEADLIGHT, spec.headlight)
        for side in (-1.0, 1.0):
            _front_card(m, front + 0.006, side * 0.6 * half, side * 0.9 * half, floor + 0.06, floor + 0.26)
        screen_a, screen_b = np.array([belt, front]), np.array([roof, front - lean])
        out = np.array([0.0, lean, roof - belt])
        out /= np.linalg.norm(out)
        hood_y = belt - 0.2
        glass_from = front - 0.25

    def on_screen(t: float, x: float) -> np.ndarray:
        y, z = screen_a + t * (screen_b - screen_a)
        return np.array([x, y, z]) + 0.008 * out

    m.use(Part.GLASS, spec.glass)
    m.card([on_screen(0.10, -0.88 * half), on_screen(0.10, 0.88 * half), on_screen(0.86, 0.88 * half),
            on_screen(0.86, -0.88 * half)], out)
    sill = hood_y + 0.24
    for side in (-1.0, 1.0):
        _side_card(m, side * (half + 0.006), [(glass_from, sill), (back + 0.28, sill), (back + 0.28, roof - 0.14),
                                              (glass_from - 0.22, roof - 0.14)])
    m.use(Part.TRIM, DARK)
    for side in (-1.0, 1.0):
        m.span(side * (half + 0.10), side * (half + 0.22), sill + 0.05, sill + 0.5, glass_from - 0.02, glass_from + 0.08)
    return back


def _rear_end(a: _Assembly, z: float, half: float, deck: float) -> None:
    """A bumper bar with tail lights, a plate and mud flaps at the back of a truck or trailer."""
    m = a.mesh
    m.use(Part.TRIM, CHASSIS).span(-half, half, deck - 0.42, deck - 0.12, z, z + 0.1)
    m.use(Part.TAILLIGHT, RED)
    for side in (-1.0, 1.0):
        _rear_card(m, z - 0.006, side * (half - 0.36), side * (half - 0.06), deck - 0.36, deck - 0.18)
    m.use(Part.PLATE, PLATE)
    _rear_card(m, z - 0.006, -0.15, 0.15, deck - 0.36, deck - 0.2)


def _mud_flaps(a: _Assembly, z: float, half_track: float, top: float) -> None:
    a.mesh.use(Part.TRIM, DARK)
    for side in (-1.0, 1.0):
        a.mesh.span(side * half_track - 0.3, side * half_track + 0.3, 0.18, top, z - 0.015, z + 0.015)


def _cargo_box(a: _Assembly, half: float, deck: float, top: float, z0: float, z1: float, colour: RGB) -> None:
    """A cargo box from ``z0`` (rear) to ``z1`` with what is painted on it, its doors and marker lights."""
    spec, m = a.spec, a.mesh
    m.use(Part.CARGO, colour).span(-half, half, deck, top, z0, z1)
    decal, tint = spec.opts.get("decal", "none"), _dusty(spec.opts.get("decal_colour", colour), spec.dirt)
    at = float(spec.opts.get("decal_at", 0.5))
    m.use(Part.DECAL, tint)
    for side in (-1.0, 1.0):
        x = side * (half + 0.006)
        if decal == "stripe":
            y = deck + at * (top - deck)
            _side_card(m, x, [(z0, y), (z1, y), (z1, y + 0.3), (z0, y + 0.3)])
        elif decal == "block":
            width = min(2.6, 0.45 * (z1 - z0))
            zc = z0 + (0.35 + 0.4 * at) * (z1 - z0)
            y = deck + 0.45 * (top - deck)
            _side_card(m, x, [(zc - 0.5 * width, y), (zc + 0.5 * width, y), (zc + 0.5 * width, top - 0.3),
                              (zc - 0.5 * width, top - 0.3)])
        elif decal == "skirt":
            y = deck + (0.2 + 0.25 * at) * (top - deck)
            _side_card(m, x, [(z0, deck), (z1, deck), (z1, y), (z0, y)])
    # Doors: a darker panel with the lines of a roll-up or a pair of swing doors.
    shade = tuple(0.86 * c for c in colour)
    m.use(Part.CARGO, shade)
    _rear_card(m, z0 - 0.006, -half + 0.08, half - 0.08, deck + 0.05, top - 0.12)
    m.use(Part.TRIM, tuple(0.55 * c for c in colour))
    if spec.opts.get("door", "roll") == "swing":
        _rear_card(m, z0 - 0.012, -0.02, 0.02, deck + 0.05, top - 0.12)
        for x in (-0.35, 0.35):
            _rear_card(m, z0 - 0.012, x - 0.015, x + 0.015, deck + 0.3, top - 0.4)
    else:
        for y in np.linspace(deck + 0.05, top - 0.12, 7)[1:-1]:
            _rear_card(m, z0 - 0.012, -half + 0.08, half - 0.08, y - 0.012, y + 0.012)
    # Clearance lights: amber at the front corners and red at the rear.
    for z, colour_, facing in ((z1 + 0.006, AMBER, _front_card), (z0 - 0.014, RED, _rear_card)):
        m.use(Part.INDICATOR, colour_)
        for x in (-half + 0.12, -0.2, 0.0, 0.2, half - 0.12):
            facing(m, z, x - 0.04, x + 0.04, top - 0.09, top - 0.03)


def _build_box_truck(spec: VehicleSpec) -> ActorModel:
    o = spec.opts
    a = _Assembly(spec)
    m = a.mesh
    size, half = float(o["size"]), 0.5 * spec.width
    front, rear = 0.5 * spec.length, -0.5 * spec.length
    floor, deck = 0.72 + 0.2 * size, 0.95 + 0.3 * size
    paint, cargo = _dusty(spec.paint, spec.dirt), _dusty(o["cargo"], spec.dirt)
    cab_w = min(spec.width, 2.0 + 0.4 * size)
    hood_y = floor + 0.62 + 0.25 * size
    back = _cab(a, front, cab_w, o["cab"], float(o["hood"]), float(o["cab_len"]), floor, hood_y, float(o["cab_roof"]),
                paint, bool(o["chrome"]))
    box_front = back - 0.12
    m.use(Part.TRIM, CHASSIS).span(-0.45, 0.45, floor - 0.22, deck, rear + 0.1, back + 0.1)
    m.span(-half + 0.1, -half + 0.6, floor - 0.25, floor + 0.15, box_front - 1.6, box_front - 0.6)   # fuel tank
    _cargo_box(a, half, deck, spec.height, rear, box_front, cargo)
    _rear_end(a, rear, half, deck)

    radius, tyre = spec.wheel_radius, spec.tyre_width
    front_z = front - 0.2 - 0.55 * float(o["hood"]) if o["cab"] == "conventional" else front - 0.95
    rear_z = rear + (0.30 if o["axles"] == 2 else 0.36) * float(o["box_len"])
    dual = size > 0.25
    a.axle("f", front_z, radius, tyre, half - 0.5 * tyre - 0.04, steers=True)
    rear_w = 2.15 * tyre if dual else tyre
    rear_zs = [rear_z] if o["axles"] == 2 else [rear_z + 0.6, rear_z - 0.6]
    for i, z in enumerate(rear_zs):
        a.axle(f"r{i}", z, radius, rear_w, half - 0.5 * rear_w - 0.03)
    _mud_flaps(a, min(rear_zs) - radius - 0.12, half - 0.5 * rear_w - 0.03, deck)
    return a.model(spec.kind)


def _build_step_van(spec: VehicleSpec) -> ActorModel:
    a = _Assembly(spec)
    m = a.mesh
    half, top = 0.5 * spec.width, spec.height
    front, rear = 0.5 * spec.length, -0.5 * spec.length
    floor = 0.5
    paint = _dusty(spec.paint, spec.dirt)
    nose, brow = front - 0.1, 1.42
    m.use(Part.TRIM, (0.14, 0.14, 0.15)).span(-half, half, floor - 0.1, floor + 0.22, front - 0.2, front)
    m.use(Part.PAINT, paint)
    m.prism([(nose, floor), (nose, 1.25), (nose - 0.42, brow), (nose - 0.80, top), (rear, top), (rear, floor)], -half, half)
    # Windscreen on the slope, a door window each side, grille and lamps.
    out = np.array([0.0, 0.38, top - brow])
    out /= np.linalg.norm(out)

    def on_screen(t: float, x: float) -> np.ndarray:
        return np.array([x, brow + t * (top - brow), nose - 0.42 - t * 0.38]) + 0.008 * out

    m.use(Part.GLASS, spec.glass)
    m.card([on_screen(0.06, -0.9 * half), on_screen(0.06, 0.9 * half), on_screen(0.80, 0.9 * half),
            on_screen(0.80, -0.9 * half)], out)
    for side in (-1.0, 1.0):
        _side_card(m, side * (half + 0.006), [(nose - 0.75, 1.5), (nose - 1.75, 1.5), (nose - 1.75, top - 0.4),
                                              (nose - 1.0, top - 0.4)])
    m.use(Part.TRIM, (0.14, 0.14, 0.15))
    _front_card(m, nose + 0.006, -0.55 * half, 0.55 * half, floor + 0.28, 1.12)
    for side in (-1.0, 1.0):       # the line of the sliding door
        _side_card(m, side * (half + 0.004), [(nose - 1.85, floor + 0.1), (nose - 1.89, floor + 0.1),
                                              (nose - 1.89, top - 0.2), (nose - 1.85, top - 0.2)])
    m.use(Part.HEADLIGHT, spec.headlight)
    for side in (-1.0, 1.0):
        _front_card(m, nose + 0.006, side * 0.62 * half, side * 0.9 * half, floor + 0.38, floor + 0.62)
    # Decal, rear door and lights as on a cargo box, drawn on the body itself.
    decal, at = spec.opts.get("decal", "none"), float(spec.opts.get("decal_at", 0.5))
    m.use(Part.DECAL, _dusty(spec.opts.get("decal_colour", paint), spec.dirt))
    for side in (-1.0, 1.0):
        x, z1 = side * (half + 0.006), nose - 2.1
        if decal in ("stripe", "skirt"):
            y = floor + (0.3 + 0.4 * at) * (top - floor)
            _side_card(m, x, [(rear + 0.1, y), (z1, y), (z1, y + 0.28), (rear + 0.1, y + 0.28)])
        elif decal == "block":
            zc = 0.5 * (rear + z1)
            _side_card(m, x, [(zc - 1.0, 1.5), (zc + 1.0, 1.5), (zc + 1.0, top - 0.45), (zc - 1.0, top - 0.45)])
    m.use(Part.TRIM, tuple(0.6 * c for c in paint))
    for y in np.linspace(floor + 0.35, top - 0.2, 7)[1:-1]:
        _rear_card(m, rear - 0.008, -half + 0.2, half - 0.2, y - 0.012, y + 0.012)
    m.use(Part.TRIM, CHASSIS).span(-half, half, floor - 0.12, floor + 0.12, rear - 0.1, rear)
    m.use(Part.TAILLIGHT, RED)
    for side in (-1.0, 1.0):
        _rear_card(m, rear - 0.008, side * (half - 0.18), side * (half - 0.04), floor + 0.3, floor + 0.75)
    m.use(Part.PLATE, PLATE)
    _rear_card(m, rear - 0.108, -0.15, 0.15, floor - 0.08, floor + 0.08)
    m.use(Part.INDICATOR, AMBER)
    for x in (-half + 0.12, -0.2, 0.0, 0.2, half - 0.12):
        _front_card(m, nose - 0.80 + 0.006, x - 0.04, x + 0.04, top - 0.03, top + 0.03)

    radius, tyre = spec.wheel_radius, spec.tyre_width
    a.axle("f", front - 1.25, radius, tyre, half - 0.5 * tyre - 0.05, steers=True)
    a.axle("r", rear + 0.27 * spec.length, radius, 2.1 * tyre, half - 1.05 * tyre - 0.04)
    return a.model(spec.kind)


def _tube_z(m: MeshBuilder, x: float, y: float, z0: float, z1: float, radius: float, sides: int = 10) -> None:
    m.frustum((x, y, z0), (x, y, z1), radius, radius, sides=sides)


def _build_tractor(spec: VehicleSpec) -> ActorModel:
    o = spec.opts
    a = _Assembly(spec)
    m = a.mesh
    front, rear = 0.5 * spec.length, -0.5 * spec.length
    cab_w, half = 2.3, 1.25
    floor, hood_y, roof = 0.9, float(o["hood_y"]), float(o["cab_roof"])
    paint = _dusty(spec.paint, spec.dirt)
    chrome = bool(o["chrome"])
    back = _cab(a, front, cab_w, o["cab"], float(o["hood"]), float(o["cab_len"]), floor, hood_y, roof, paint, chrome)
    top = roof
    if o["sleeper"]:
        sleeper_back = back - float(o["sleeper"])
        top = float(o["sleeper_roof"])
        m.use(Part.PAINT, paint)
        m.prism([(back, floor), (back + 0.5, top), (sleeper_back, top), (sleeper_back, floor)], -0.5 * cab_w, 0.5 * cab_w)
        m.use(Part.GLASS, spec.glass)
        for side in (-1.0, 1.0):
            _side_card(m, side * (0.5 * cab_w + 0.006), [(back - 0.35, roof - 0.75), (back - 0.85, roof - 0.75),
                                                         (back - 0.85, roof - 0.3), (back - 0.35, roof - 0.3)])
        back = sleeper_back
    if o["fairing"]:
        peak = max(top + 0.15, 3.95)
        start = back + (0.5 if o["sleeper"] else float(o["cab_len"]) - 0.5)
        m.use(Part.PAINT, paint)
        m.wedge([(start + 0.6, top), (back + 0.05, peak), (back, peak), (back, top)],
                [0.42 * cab_w, 0.5 * cab_w, 0.5 * cab_w, 0.5 * cab_w])
        top = peak

    # Frame, tanks, stacks and the fifth wheel.
    m.use(Part.TRIM, CHASSIS).span(-0.45, 0.45, 0.72, 1.02, rear + 0.05, front - 0.6)
    tank = CHROME if chrome else paint
    m.use(Part.CHROME if chrome else Part.PAINT, tank)
    tank_front = back + float(o["sleeper"]) + 0.9
    for side in (-1.0, 1.0):
        _tube_z(m, side * (0.5 * cab_w - 0.28), 0.72, tank_front - 1.5, tank_front, 0.31)
    m.use(Part.CHROME, CHROME)
    stacks = int(o["stacks"])
    for side in ((-1.0, 1.0) if stacks == 2 else (1.0,) if stacks == 1 else ()):
        x = side * (0.5 * cab_w - 0.08)
        m.frustum((x, 1.0, back - 0.14), (x, top + 0.25, back - 0.14), 0.075, 0.075, sides=8)
    tandem = rear + (1.5 if o["axles"] == 3 else 0.9)
    fifth = tandem + 0.15
    m.use(Part.TRIM, DARK).frustum((0.0, 1.20, fifth), (0.0, 1.28, fifth), 0.48, 0.48, sides=12)
    a.anchors["hitch"] = np.array([0.0, 1.28, fifth])
    m.use(Part.TAILLIGHT, RED)
    for side in (-1.0, 1.0):
        _rear_card(m, rear + 0.044, side * 0.44, side * 0.2, 0.78, 0.96)
    m.use(Part.PLATE, PLATE)
    _rear_card(m, rear + 0.044, -0.15, 0.15, 0.8, 0.94)

    radius, tyre = spec.wheel_radius, spec.tyre_width
    front_z = front - 0.2 - 0.5 * float(o["hood"]) if o["cab"] == "conventional" else front - 1.35
    a.axle("f", front_z, radius, tyre, half - 0.5 * tyre - 0.06, steers=True)
    rear_w = 2.1 * tyre
    rear_zs = [tandem + 0.67, tandem - 0.67] if o["axles"] == 3 else [tandem]
    for i, z in enumerate(rear_zs):
        a.axle(f"r{i}", z, radius, rear_w, half - 0.5 * rear_w - 0.02)
    _mud_flaps(a, min(rear_zs) - radius - 0.1, half - 0.5 * rear_w - 0.02, 1.0)
    trailer = _build_trailer(spec.trailer) if spec.trailer is not None else None
    return a.model(spec.kind, trailer)


def _build_trailer(spec: VehicleSpec) -> ActorModel:
    o = spec.opts
    a = _Assembly(spec)
    m = a.mesh
    kind = o["type"]
    front, rear = 0.5 * spec.length, -0.5 * spec.length
    half, deck = 1.3, 1.32
    colour = _dusty(o["cargo"], spec.dirt)
    radius, tyre = spec.wheel_radius, 2.1 * spec.tyre_width
    half_track = half - 0.5 * tyre - 0.02
    tandem = rear + float(o["slide"]) + 0.62
    gear = front - 3.0

    m.use(Part.TRIM, CHASSIS).span(-0.5, 0.5, deck - 0.22, deck, rear + 0.2, front - 1.4)
    m.span(-0.6, 0.6, deck - 0.5, deck - 0.2, tandem - 1.2, tandem + 1.2)        # the bogie
    for side in (-1.0, 1.0):                                                   # landing gear
        m.span(side * 0.62 - 0.06, side * 0.62 + 0.06, 0.3, deck, gear - 0.06, gear + 0.06)
        m.span(side * 0.62 - 0.14, side * 0.62 + 0.14, 0.24, 0.3, gear - 0.14, gear + 0.14)

    if kind in ("dry_van", "reefer"):
        _cargo_box(a, half, deck, spec.height, rear, front, colour)
        if kind == "reefer":
            m.use(Part.TRIM, (0.78, 0.78, 0.77)).span(-0.95, 0.95, spec.height - 1.6, spec.height - 0.15, front, front + 0.38)
            m.use(Part.TRIM, DARK)
            _front_card(m, front + 0.386, -0.7, 0.7, spec.height - 1.2, spec.height - 0.5)
        if o["skirts"]:
            m.use(Part.CARGO, colour)
            for side in (-1.0, 1.0):
                m.span(side * half - 0.02, side * half + 0.02, 0.42, deck, tandem + 1.35, gear - 0.4)
    elif kind == "flatbed":
        m.use(Part.CARGO, colour).span(-half, half, deck - 0.02, deck + 0.14, rear, front)
        m.span(-half, half, deck + 0.14, deck + 1.3, front - 0.08, front)                   # headboard
        _flatbed_load(m, o, deck + 0.14, rear + 0.5, front - 0.4, half)
        m.use(Part.INDICATOR, AMBER)
        for side in (-1.0, 1.0):
            for z in np.linspace(rear + 0.5, front - 0.5, 5):
                _side_card(m, side * (half + 0.006), [(z - 0.05, deck + 0.02), (z + 0.05, deck + 0.02),
                                                      (z + 0.05, deck + 0.09), (z - 0.05, deck + 0.09)])
    else:
        centre, r = deck + 1.2, 1.15
        m.use(Part.CARGO, colour)
        m.frustum((0.0, centre, rear + 0.45), (0.0, centre, front - 0.45), r, r, sides=14)
        m.frustum((0.0, centre, rear + 0.45), (0.0, centre, rear + 0.15), r, 0.62 * r, sides=14)
        m.frustum((0.0, centre, front - 0.45), (0.0, centre, front - 0.15), r, 0.62 * r, sides=14)
        m.use(Part.TRIM, CHASSIS)
        for z in (tandem, gear, 0.5 * (tandem + gear)):
            m.span(-0.9, 0.9, deck - 0.05, centre - 0.5, z - 0.12, z + 0.12)
        for z in (front - 3.5, rear + 3.5):                                        # hatches along the top
            m.frustum((0.0, centre + r - 0.02, z), (0.0, centre + r + 0.16, z), 0.3, 0.3, sides=8)
        m.use(Part.DECAL, _dusty(o.get("decal_colour", colour), spec.dirt))
        if o.get("decal") != "none":
            for side in (-1.0, 1.0):
                m.span(side * (r + 0.005) - 0.004, side * (r + 0.005) + 0.004, centre - 0.12, centre + 0.12,
                       rear + 1.2, front - 1.2)
    _rear_end(a, rear, half, deck)
    for i, z in enumerate((tandem + 0.62, tandem - 0.62)):
        a.axle(f"t{i}", z, radius, tyre, half_track)
    _mud_flaps(a, tandem - 0.62 - radius - 0.1, half_track, deck - 0.2)
    a.anchors["kingpin"] = np.array([0.0, 1.28, front - 0.95])
    return a.model("trailer")


def _flatbed_load(m: MeshBuilder, o: Dict[str, object], deck: float, z0: float, z1: float, half: float) -> None:
    rng = np.random.default_rng(int(o.get("load_seed", 0)))
    load = o.get("load", "none")
    if load == "lumber":
        z = z1
        while z - 3.0 > z0:
            length = _u(rng, 3.0, 5.0)
            m.use(Part.CARGO, tuple(c * _u(rng, 0.85, 1.05) for c in WOOD))
            for x in (-0.62, 0.62):
                m.span(x - 0.58, x + 0.58, deck, deck + _u(rng, 0.8, 1.5), max(z - length, z0), z)
            z -= length + 0.3
    elif load == "crates":
        z = z1
        while z - 1.0 > z0:
            w, h, d = _u(rng, 1.0, 2.3), _u(rng, 0.7, 2.0), _u(rng, 1.0, 2.4)
            m.use(Part.CARGO, tuple(c * _u(rng, 0.7, 1.1) for c in (0.62, 0.55, 0.42)))
            x = _u(rng, -(half - 0.5 * w - 0.05), half - 0.5 * w - 0.05)
            m.span(x - 0.5 * w, x + 0.5 * w, deck, deck + h, max(z - d, z0), z)
            z -= d + _u(rng, 0.1, 1.2)
    elif load == "pipes":
        r = _u(rng, 0.26, 0.42)
        m.use(Part.CARGO, (0.45, 0.46, 0.48))
        across = int((2.0 * half - 0.1) // (2.0 * r))
        for row in range(2):
            n = across - row
            for i in range(n):
                x = (i - 0.5 * (n - 1)) * 2.0 * r
                _tube_z(m, x, deck + r + row * 1.74 * r, z0 + 0.3, z1 - 0.2, r, sides=8)
    elif load == "tarp":
        top = deck + _u(rng, 1.4, 2.4)
        m.use(Part.CARGO, _pick(rng, (((0.12, 0.25, 0.55), 1), ((0.10, 0.10, 0.11), 1), ((0.15, 0.38, 0.22), 1),
                                      ((0.55, 0.50, 0.42), 1))))
        m.wedge([(z1, deck), (z1 - 0.3, top), (z0 + 0.3, top), (z0, deck)],
                [half - 0.05, half - 0.3, half - 0.3, half - 0.05])


# -- two wheels -----------------------------------------------------------------


def _build_motorcycle(spec: VehicleSpec) -> ActorModel:
    o = spec.opts
    style = o["style"]
    a = _Assembly(spec)
    m = a.mesh
    r = spec.wheel_radius
    zf, zr = 0.5 * spec.wheelbase, -0.5 * spec.wheelbase
    paint = _dusty(spec.paint, spec.dirt)
    metal = CHROME if o["chrome"] else (0.16, 0.16, 0.17)
    metal_part = Part.CHROME if o["chrome"] else Part.TRIM
    head_y = {"standard": 1.0, "sport": 0.9, "cruiser": 0.95, "scooter": 0.95}[style]
    rake = math.radians({"standard": 26.0, "sport": 24.0, "cruiser": 33.0, "scooter": 26.0}[style])
    head_z = zf - (head_y - r) * math.tan(rake)
    seat_y = {"standard": 0.80, "sport": 0.81, "cruiser": 0.68, "scooter": 0.76}[style]
    seat_front = {"standard": 0.02, "sport": 0.0, "cruiser": -0.12, "scooter": 0.0}[style]
    seat_rear = zr + 0.02

    m.use(metal_part, metal)
    for side in (-1.0, 1.0):
        m.frustum((side * 0.09, r, zf), (side * 0.09, head_y + 0.03, head_z - 0.03 * math.tan(rake)), 0.028, 0.028, sides=6)
        m.frustum((side * 0.11, 0.42, zr + r + 0.2), (side * 0.11, r, zr), 0.03, 0.025, sides=5)

    if style == "scooter":
        m.use(Part.PAINT, paint)
        m.wedge([(head_z + 0.12, head_y + 0.02), (head_z + 0.19, head_y - 0.28), (head_z + 0.08, 0.30),
                 (head_z - 0.08, 0.30), (head_z - 0.10, head_y)], [0.17, 0.21, 0.21, 0.21, 0.17])
        m.span(-0.2, 0.2, 0.22, 0.30, zr + r + 0.05, head_z)
        m.wedge([(seat_front - 0.02, 0.30), (seat_front - 0.02, seat_y - 0.09), (seat_rear - 0.25, seat_y - 0.03),
                 (seat_rear - 0.30, 0.5), (zr + r * 0.2, 0.3)], [0.17, 0.17, 0.14, 0.12, 0.15])
        m.use(Part.HEADLIGHT, spec.headlight)
        _front_card(m, head_z + 0.165, -0.08, 0.08, head_y - 0.22, head_y - 0.09)
    else:
        m.use(metal_part, metal)
        m.wedge([(zr + r + 0.10, 0.26), (zr + r + 0.10, 0.60), (zf - r - 0.14, 0.62), (zf - r - 0.22, 0.26)],
                [0.15, 0.15, 0.17, 0.17])
        tank_y = head_y - {"standard": 0.05, "sport": 0.0, "cruiser": 0.14}[style]
        m.use(Part.PAINT, paint)
        m.wedge([(head_z - 0.06, head_y - 0.10), (head_z - 0.14, tank_y), (seat_front, tank_y - 0.07),
                 (seat_front, 0.60), (head_z - 0.02, 0.60)], [0.11, 0.17, 0.15, 0.13, 0.10])
        m.span(-0.13, 0.13, 0.52, seat_y - 0.08, zr + r * 0.75, seat_front)
        if style == "sport":
            m.wedge([(head_z + 0.02, head_y + 0.14), (head_z + 0.36, head_y - 0.04), (head_z + 0.42, head_y - 0.22),
                     (head_z + 0.14, head_y - 0.52), (head_z - 0.16, head_y - 0.46), (head_z - 0.12, head_y + 0.04)],
                    [0.15, 0.13, 0.10, 0.14, 0.17, 0.17])
            m.use(Part.GLASS, spec.glass)
            m.card([(-0.11, head_y + 0.15, head_z + 0.03), (0.11, head_y + 0.15, head_z + 0.03),
                    (0.10, head_y - 0.02, head_z + 0.345), (-0.10, head_y - 0.02, head_z + 0.345)], (0.0, 0.9, 0.45))
            m.use(Part.HEADLIGHT, spec.headlight)
            m.card([(-0.09, head_y - 0.21, head_z + 0.427), (0.09, head_y - 0.21, head_z + 0.427),
                    (0.11, head_y - 0.06, head_z + 0.375), (-0.11, head_y - 0.06, head_z + 0.375)], (0.0, 0.3, 1.0))
        else:
            lamp_y, lamp_z = head_y - 0.06, head_z + 0.12
            m.use(metal_part, metal).frustum((0.0, lamp_y, lamp_z), (0.0, lamp_y, lamp_z + 0.15), 0.07, 0.095, sides=8)
            m.use(Part.HEADLIGHT, spec.headlight)
            m.frustum((0.0, lamp_y, lamp_z + 0.15), (0.0, lamp_y, lamp_z + 0.165), 0.085, 0.08, sides=8)

    # Seat, tail and what hangs behind it.
    m.use(Part.TRIM, (0.09, 0.09, 0.10)).span(-0.15, 0.15, seat_y - 0.09, seat_y, seat_rear, seat_front)
    lift = 0.07 if style == "sport" else 0.0
    m.use(Part.PAINT, paint)
    m.wedge([(seat_rear, seat_y - 0.01), (seat_rear - 0.32, seat_y + lift), (seat_rear - 0.32, seat_y + lift - 0.10),
             (seat_rear, seat_y - 0.2)], [0.14, 0.06, 0.06, 0.14])
    m.use(Part.TAILLIGHT, RED)
    _rear_card(m, seat_rear - 0.326, -0.05, 0.05, seat_y + lift - 0.085, seat_y + lift - 0.015)
    m.use(Part.TRIM, DARK).span(-0.09, 0.09, seat_y + lift - 0.34, seat_y + lift - 0.1, seat_rear - 0.33, seat_rear - 0.30)
    m.use(Part.PLATE, PLATE)
    _rear_card(m, seat_rear - 0.336, -0.07, 0.07, seat_y + lift - 0.31, seat_y + lift - 0.2)
    m.use(Part.CHROME, CHROME)
    pipe_y = 0.34 + (0.16 if style == "sport" else 0.0)
    m.frustum((0.19, 0.34, zf - r - 0.35), (0.21, pipe_y, zr - 0.05), 0.04, 0.06, sides=8)

    # Bars and mirrors.
    bar_dy, bar_dz, bar_w = {"standard": (0.12, -0.10, 0.74), "sport": (0.0, 0.02, 0.62),
                             "cruiser": (0.20, -0.28, 0.82), "scooter": (0.08, -0.05, 0.66)}[style]
    bar_y, bar_z = head_y + bar_dy, head_z + bar_dz
    m.use(Part.TRIM, DARK)
    m.frustum((0.0, head_y, head_z), (0.0, bar_y, bar_z), 0.022, 0.022, sides=5)
    m.span(-0.5 * bar_w, 0.5 * bar_w, bar_y - 0.016, bar_y + 0.016, bar_z - 0.016, bar_z + 0.016)
    if style != "sport":
        for side in (-1.0, 1.0):
            x = side * (0.5 * bar_w - 0.1)
            m.frustum((x, bar_y, bar_z), (x * 1.08, bar_y + 0.2, bar_z), 0.008, 0.008, sides=4)
            m.span(x * 1.08 - 0.06, x * 1.08 + 0.06, bar_y + 0.18, bar_y + 0.26, bar_z - 0.012, bar_z + 0.012)

    a.wheel("wheel_f", (0.0, r, zf), r, spec.tyre_width, steers=True)
    a.wheel("wheel_r", (0.0, r, zr), r, float(o["rear_tyre"]))
    seat_z = seat_front - 0.24
    pegs = {"standard": (0.20, 0.34, 0.06), "sport": (0.20, 0.43, -0.14), "cruiser": (0.25, 0.32, 0.55),
            "scooter": (0.13, 0.32, 0.42)}[style]
    a.anchors.update({
        "seat": np.array([0.0, seat_y, seat_z]), "pillion": np.array([0.0, seat_y + 0.5 * lift, seat_z - 0.36]),
        "grip_l": np.array([-0.5 * bar_w + 0.06, bar_y, bar_z]), "grip_r": np.array([0.5 * bar_w - 0.06, bar_y, bar_z]),
        "foot_l": np.array([-pegs[0], pegs[1], seat_z + pegs[2]]), "foot_r": np.array([pegs[0], pegs[1], seat_z + pegs[2]]),
    })
    a.rig["lean"] = {"standard": 0.25, "sport": 0.72, "cruiser": -0.06, "scooter": 0.08}[style]
    return a.model(spec.kind)


def _spoked_wheel(radius: float, width: float, tyre: RGB, metal: RGB, spokes: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """A bicycle wheel about its hub, axle along x: a thin tyre on spokes."""
    m = MeshBuilder()
    thick = max(0.03, 1.1 * width)
    sides = 14
    rings = []
    for i in range(sides + 1):
        angle = 2.0 * math.pi * i / sides
        c, s = math.cos(angle), math.sin(angle)
        rings.append([(x, rad * c, rad * s) for x, rad in ((-0.5 * width, radius), (0.5 * width, radius),
                                                           (0.5 * width, radius - thick), (-0.5 * width, radius - thick))])
    m.use(Part.TYRE, tyre).loft(rings, caps=False)
    m.use(Part.CHROME, metal)
    for i in range(spokes):
        angle = 2.0 * math.pi * i / spokes
        tip = (0.0, (radius - thick) * math.cos(angle), (radius - thick) * math.sin(angle))
        m.frustum((0.0, 0.0, 0.0), tip, 0.007, 0.007, sides=3)
    m.frustum((-0.04, 0.0, 0.0), (0.04, 0.0, 0.0), 0.022, 0.022, sides=6)
    triangles, parts, _ = m.arrays()
    return triangles, parts


def _build_bicycle(spec: VehicleSpec) -> ActorModel:
    o = spec.opts
    style = o["style"]
    extras = set(spec.accessories)
    a = _Assembly(spec)
    m = a.mesh
    r = spec.wheel_radius
    rider = float(o["rider_height"])
    scale = rider / 1.75
    zf, zr = 0.5 * spec.wheelbase, -0.5 * spec.wheelbase
    paint = _dusty(spec.paint, spec.dirt)
    tube = 0.017 if style == "road" else 0.021

    crank = 0.17 * min(1.0, scale)
    bb = np.array([0.0, max(r - 0.06, crank + 0.07), zr + 0.42 * (0.4 + 0.6 * scale)])
    saddle_y = bb[1] + 0.335 * rider
    seat_dir = np.array([0.0, math.sin(math.radians(73.0)), -math.cos(math.radians(73.0))])
    saddle = bb + seat_dir * ((saddle_y - bb[1]) / seat_dir[1])
    cluster = bb + seat_dir * (0.30 * rider)
    head_low = np.array([0.0, 2.0 * r + 0.05, zf - 0.11 - 0.25 * r])
    head_len = {"road": 0.13, "mountain": 0.13, "city": 0.20, "kids": 0.12}[style] * scale
    head_dir = np.array([0.0, math.cos(math.radians(18.0)), -math.sin(math.radians(18.0))])
    head_top = head_low + head_dir * head_len
    if style == "road":
        # A road bike's top tube is level with its seat cluster or a little below.
        head_top[1] = max(head_top[1], cluster[1] - 0.04)
        head_top[2] = head_low[2] - (head_top[1] - head_low[1]) * math.tan(math.radians(18.0))

    def tubes(pairs, radius=tube):
        for p0, p1 in pairs:
            m.frustum(p0, p1, radius, radius, sides=5)

    m.use(Part.FRAME, paint)
    top_from = bb + seat_dir * (0.13 * rider) if "step_through" in extras else cluster
    top_to = head_low + head_dir * 0.03 if "step_through" in extras else head_top
    tubes([(bb, cluster), (top_from, top_to), (head_low, bb), (head_low, head_top)])
    for side in (-1.0, 1.0):
        hub_r, hub_f = np.array([side * 0.055, r, zr]), np.array([side * 0.045, r, zf])
        tubes([(bb + [side * 0.03, 0, 0], hub_r), (cluster + [side * 0.02, 0, 0], hub_r),
               (head_low + [side * 0.04, 0, 0], hub_f)], radius=0.7 * tube)
    m.use(Part.CHROME, CHROME)
    tubes([(cluster, saddle)], radius=0.013)
    stem_dz = {"road": 0.09, "mountain": 0.06, "city": -0.02, "kids": 0.03}[style]
    stem_dy = {"road": 0.02, "mountain": 0.05, "city": 0.14, "kids": 0.10}[style]
    bar = head_top + np.array([0.0, stem_dy + 0.03, stem_dz])
    tubes([(head_top, head_top + head_dir * 0.03), (head_top + head_dir * 0.03, bar)], radius=0.014)
    bar_w = {"road": 0.42, "mountain": 0.68, "city": 0.60, "kids": 0.48}[style] * (0.6 + 0.4 * scale)
    m.use(Part.TRIM, DARK)
    grips = []
    for side in (-1.0, 1.0):
        end = bar + np.array([side * 0.5 * bar_w, 0.0, 0.0])
        if style == "road":
            hood = end + np.array([0.0, 0.0, 0.08])
            tubes([(bar, end), (end, hood), (hood, hood + np.array([0.0, -0.12, 0.0]))], radius=0.012)
            grips.append(hood)
        elif style == "city":
            grip = end + np.array([0.0, 0.03, -0.12])
            tubes([(bar, end + [0.0, 0.0, -0.02]), (end + [0.0, 0.0, -0.02], grip)], radius=0.012)
            grips.append(grip)
        else:
            tubes([(bar, end)], radius=0.012)
            grips.append(end - np.array([side * 0.05, 0.0, 0.0]))
    m.use(Part.TRIM, (0.09, 0.09, 0.10))
    m.wedge([(saddle[2] + 0.13, saddle[1] + 0.01), (saddle[2] + 0.13, saddle[1] + 0.04), (saddle[2] - 0.13, saddle[1] + 0.05),
             (saddle[2] - 0.13, saddle[1])], [0.025, 0.025, 0.075, 0.075])
    m.frustum((0.062, bb[1], bb[2]), (0.062, r, zr), 0.007, 0.007, sides=3)                     # chain

    if "rack" in extras or "basket" in extras:
        m.use(Part.TRIM, (0.25, 0.25, 0.26))
    if "rack" in extras:
        m.span(-0.07, 0.07, 2.0 * r + 0.05, 2.0 * r + 0.065, zr - 0.22, zr + 0.14)
        for side in (-1.0, 1.0):
            m.frustum((side * 0.06, 2.0 * r + 0.05, zr - 0.15), (side * 0.06, r, zr), 0.006, 0.006, sides=3)
    if "basket" in extras:
        y, z = bar[1] - 0.24, bar[2] + 0.22
        m.span(-0.17, 0.17, y, y + 0.02, z - 0.13, z + 0.13)
        for dx, dz, w, d in ((-0.17, 0.0, 0.012, 0.26), (0.17, 0.0, 0.012, 0.26), (0.0, -0.13, 0.34, 0.012), (0.0, 0.13, 0.34, 0.012)):
            m.box((dx, y + 0.11, z + dz), (w, 0.2, d))
    if "lights" in extras:
        m.use(Part.HEADLIGHT, HEADLIGHTS["led"])
        m.frustum((0.0, bar[1] - 0.02, bar[2] + 0.04), (0.0, bar[1] - 0.02, bar[2] + 0.07), 0.022, 0.022, sides=6)
        m.use(Part.TAILLIGHT, RED)
        m.frustum((0.0, saddle[1] - 0.09, saddle[2] - 0.05), (0.0, saddle[1] - 0.09, saddle[2] - 0.075), 0.02, 0.02, sides=6)

    # The crank turns as one bone; each pedal follows it but stays level.
    pedal_x = 0.13
    crank_bone = a.bone("crank")
    m.use(Part.CHROME, CHROME, bone=crank_bone)
    m.frustum((0.045, bb[1], bb[2]), (0.058, bb[1], bb[2]), 0.085 * min(1.0, scale + 0.1), 0.085 * min(1.0, scale + 0.1), sides=10)
    m.frustum((-0.06, bb[1], bb[2]), (0.06, bb[1], bb[2]), 0.02, 0.02, sides=5)
    for side, down in ((1.0, -1.0), (-1.0, 1.0)):
        m.use(Part.CHROME, CHROME, bone=crank_bone)
        x = side * (pedal_x - 0.05)
        m.frustum((x, bb[1], bb[2]), (x, bb[1] + down * crank, bb[2]), 0.012, 0.012, sides=4)
        bone = a.bone("pedal_r" if side > 0 else "pedal_l")
        m.use(Part.TRIM, DARK, bone=bone)
        m.box((side * pedal_x, bb[1] + down * crank, bb[2]), (0.09, 0.02, 0.07))
    m.bone = 0

    tyre_colour = (0.07, 0.07, 0.075)
    for name, z in (("wheel_f", zf), ("wheel_r", zr)):
        triangles, parts = _spoked_wheel(r, spec.tyre_width, tyre_colour, (0.62, 0.63, 0.65))
        bone = a.bone(name)
        m.add(triangles, parts, bone=bone, offset=(0.0, r, z))
        a.wheels.append(Wheel(bone, (0.0, r, z), r, name == "wheel_f"))
    a.anchors.update({"seat": saddle + np.array([0.0, 0.05, 0.0]), "grip_l": grips[0], "grip_r": grips[1],
                      "bb": bb})
    a.rig.update({"crank": crank, "pedal_x": pedal_x, "crank_bone": crank_bone,
                  "lean": {"road": 0.78, "mountain": 0.52, "city": 0.16, "kids": 0.22}[style]})
    return a.model(spec.kind)


def build_vehicle(spec: VehicleSpec) -> ActorModel:
    """The mesh of ``spec``.  A semi's model carries its trailer in ``.trailer``."""
    if spec.kind in _CAR_DIMS:
        return _build_car(spec)
    builders = {"box_truck": _build_box_truck, "step_van": _build_step_van, "semi": _build_tractor,
                "trailer": _build_trailer, "motorcycle": _build_motorcycle, "bicycle": _build_bicycle}
    return builders[spec.kind](spec)


# -- posing ---------------------------------------------------------------------


def trailer_offset(model: ActorModel, articulation: float = 0.0) -> Tuple[np.ndarray, float]:
    """Where a coupled trailer's origin is in the tractor's frame, and its yaw there.

    ``articulation`` is the angle between tractor and trailer at the kingpin [rad].
    """
    hitch, kingpin = model.anchors["hitch"], model.trailer.anchors["kingpin"]
    position = hitch - rot_y(articulation) @ kingpin
    return np.array([position[0], 0.0, position[2]]), articulation


def assembled(model: ActorModel, spin: float = 0.0, steer: float = 0.0, articulation: float = 0.0) -> np.ndarray:
    """All the triangles of a vehicle, wheels turned and any trailer coupled on."""
    from .mesh import wheel_pose
    out = [model.posed(wheel_pose(model, spin, steer))]
    if model.trailer is not None:
        position, yaw = trailer_offset(model, articulation)
        out.append(placed(model.trailer.posed(wheel_pose(model.trailer, spin)), position, yaw))
    return np.concatenate(out)


def pedal_pose(model: ActorModel, crank_angle: float = 0.0, spin: Optional[float] = None) -> np.ndarray:
    """Bone matrices of a bicycle with its cranks at ``crank_angle`` [rad].

    The wheels turn 2.6 times as fast as the cranks unless ``spin`` gives
    their own angle (coasting).
    """
    from .mesh import wheel_pose
    matrices = wheel_pose(model, 2.6 * crank_angle if spin is None else spin)
    bb = model.anchors["bb"]
    turn = rot_x(crank_angle)
    matrices[model.rig["crank_bone"]] = about(turn, bb)
    for name, x, down in (("pedal_r", 1.0, -1.0), ("pedal_l", -1.0, 1.0)):
        arm = np.array([0.0, down * model.rig["crank"], 0.0])
        matrices[model.bone_names.index(name)][:3, 3] = turn @ arm - arm
    return matrices


def pedal_positions(model: ActorModel, crank_angle: float = 0.0) -> Dict[str, np.ndarray]:
    """Where the two pedals are with the cranks at ``crank_angle``."""
    bb, turn = model.anchors["bb"], rot_x(crank_angle)
    return {tag: bb + turn @ np.array([0.0, down * model.rig["crank"], 0.0]) + np.array([x * model.rig["pedal_x"], 0.0, 0.0])
            for tag, x, down in (("foot_r", 1.0, -1.0), ("foot_l", -1.0, 1.0))}


__all__ = [
    "CAR_KINDS", "TRUCK_KINDS", "VEHICLE_KINDS", "VEHICLE_MIX", "VehicleSpec", "assembled", "build_vehicle",
    "pedal_pose", "pedal_positions", "random_lamps", "random_vehicle_spec", "trailer_offset",
]

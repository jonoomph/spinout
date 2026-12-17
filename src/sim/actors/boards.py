"""Scooters, electric scooters, skateboards and one-wheeled boards, and the people who ride them.

    spec = random_board_spec(seed, "e_scooter", child=False)
    model = build_board(spec)                       # the board alone (lying about, or parked)
    rider = build_board_rider(model, person)        # the board with someone stood on it
    rider.posed(pose_board_rider(rider, "kick", 0.3))

Each board is in the actor's frame (x right, y up, z forward, the origin on the ground under
the middle of its length), with a bone for each wheel (or pair of wheels on one axle).

A rider stands, and is posed by where their feet and hands go: each leg and arm reaches its
foot or hand, its knee forward and its elbow back.  Three loops:

``kick``  a push along the ground with one foot, the other on the deck (a kick scooter; a
          skateboard's rider turns towards the nose to push); on a board with a motor, the
          same as ``ride``.
``ride``  both feet on the deck, rocking a little: facing ahead on a scooter, side on to the
          way it goes on a skateboard or a one-wheel.
``stand`` stopped, with a foot down beside the deck.

Every loop ends where it began, and ``kick`` and ``ride`` both begin with both feet on the
deck, so the one follows the other without a jump.  The wheels turn a whole number of times
in a loop (:func:`loop_length` metres), so a loop played by the distance gone keeps them
rolling true.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .mesh import ActorModel, MeshBuilder, Part, Wheel, about, merge, rot_x, rot_y, rot_z, wheel_pose
from .people import BONES, PersonSpec, build_person, random_person_spec

RGB = Tuple[float, float, float]

BOARD_KINDS = ("kick_scooter", "e_scooter", "skateboard", "onewheel")
POWERED = ("e_scooter", "onewheel")
SIDE_ON = ("skateboard", "onewheel")            # ridden side on to the way they go
LOOPS = ("kick", "ride", "stand")

# Colours: bright for children's scooters and skateboards, sober for the rest, and the rental
# fleets' loud ones for some electric scooters.
BRIGHT = ((0.85, 0.12, 0.10), (0.10, 0.45, 0.85), (0.95, 0.55, 0.05), (0.55, 0.15, 0.65), (0.10, 0.65, 0.30),
          (0.95, 0.35, 0.60), (0.20, 0.75, 0.80), (0.92, 0.80, 0.10))
SOBER = ((0.08, 0.08, 0.09), (0.30, 0.31, 0.33), (0.55, 0.56, 0.58), (0.82, 0.82, 0.80), (0.12, 0.18, 0.32))
RENTAL = ((0.45, 0.85, 0.15), (0.95, 0.45, 0.05), (0.90, 0.10, 0.20), (0.15, 0.70, 0.75))
TYRE = (0.07, 0.07, 0.075)
METAL = (0.70, 0.71, 0.73)
GRIP = (0.06, 0.06, 0.065)
URETHANE = ((0.92, 0.90, 0.80), (0.95, 0.85, 0.20), (0.85, 0.20, 0.15), (0.20, 0.55, 0.85), (0.95, 0.95, 0.95))


@dataclass(frozen=True)
class BoardSpec:
    """One board: what it is, how big, its colours and how fast it goes."""

    seed: int
    kind: str
    child: bool
    paint: RGB
    accent: RGB
    wheel_radius: float
    deck_length: float
    deck_width: float
    deck_top: float               # height of the top of the deck [m]
    stem: float                   # height of the bar above the ground (scooters) [m]
    bar: float                    # width of the bar [m]
    length: float                 # nose to tail [m]
    cruise: float                 # the speed it is ridden at [m/s]
    rental: bool = False


def _rng(seed: int, tag: str) -> np.random.Generator:
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, zlib.crc32(tag.encode())])


def _shade(rng, colour) -> RGB:
    gain = float(rng.uniform(0.85, 1.1))
    return tuple(float(np.clip(c * gain + rng.normal(0.0, 0.015), 0.02, 0.97)) for c in colour)


def _pick(rng, table) -> RGB:
    return _shade(rng, table[int(rng.integers(len(table)))])


def random_board_spec(seed: int, kind: Optional[str] = None, child: Optional[bool] = None) -> BoardSpec:
    """The board of ``seed``: of ``kind`` (drawn when left out), a child's or an adult's."""
    rng = _rng(seed, "board")
    if kind is None:
        kind = str(rng.choice(BOARD_KINDS, p=[0.30, 0.35, 0.22, 0.13]))
    if kind not in BOARD_KINDS:
        raise ValueError(f"unknown board kind {kind!r}; choose from {BOARD_KINDS}")
    if child is None:
        child = bool(rng.random() < {"kick_scooter": 0.55, "e_scooter": 0.15, "skateboard": 0.3, "onewheel": 0.0}[kind])
    if kind == "onewheel":
        child = False                                      # nobody makes them small
    k = 0.78 if child else 1.0
    rental = False
    if kind == "kick_scooter":
        r = (0.05 if child else 0.06) * float(rng.uniform(0.95, 1.1))
        deck_l, deck_w, top = (0.42 if child else 0.55) * float(rng.uniform(0.95, 1.05)), 0.11 * k, r + 0.035
        stem, bar = (0.72 if child else 0.98) * float(rng.uniform(0.96, 1.04)), 0.34 if child else 0.44
        paint = _pick(rng, BRIGHT) if child or rng.random() < 0.4 else _pick(rng, SOBER)
        cruise = (2.4 if child else 3.4) * float(rng.uniform(0.85, 1.15))
        length = deck_l + 2.0 * r + 0.10
    elif kind == "e_scooter":
        rental = (not child) and rng.random() < 0.4
        r = (0.08 if child else 0.11) * float(rng.uniform(0.95, 1.08))
        deck_l, deck_w, top = (0.45 if child else 0.56) * float(rng.uniform(0.95, 1.06)), (0.13 if child else 0.16), r + 0.05
        stem, bar = (0.82 if child else 1.06) * float(rng.uniform(0.97, 1.03)), 0.40 if child else 0.50
        paint = _pick(rng, RENTAL) if rental else (_pick(rng, BRIGHT) if child else _pick(rng, SOBER[:3]))
        cruise = (3.3 if child else 5.4) * float(rng.uniform(0.85, 1.1))
        length = deck_l + 2.0 * r + 0.25
    elif kind == "skateboard":
        r = 0.027
        deck_l, deck_w = (0.70 if child else 0.80) * float(rng.uniform(0.97, 1.03)), (0.18 if child else 0.205)
        top, stem, bar = 0.105, 0.0, 0.0
        paint = _pick(rng, BRIGHT + SOBER)
        cruise = (2.6 if child else 3.6) * float(rng.uniform(0.85, 1.15))
        length = deck_l
    else:
        r = 0.145
        deck_l, deck_w, top = 0.70, 0.23, 0.215
        stem, bar = 0.0, 0.0
        paint = _pick(rng, SOBER)
        cruise = 4.8 * float(rng.uniform(0.85, 1.12))
        length = deck_l
    accent = _pick(rng, URETHANE) if kind == "skateboard" else (_pick(rng, BRIGHT) if rng.random() < 0.5 else GRIP)
    return BoardSpec(seed=seed, kind=kind, child=bool(child), paint=paint, accent=accent, wheel_radius=float(r),
                     deck_length=float(deck_l), deck_width=float(deck_w), deck_top=float(top), stem=float(stem),
                     bar=float(bar), length=float(length), cruise=float(cruise), rental=rental)


# -- meshes ---------------------------------------------------------------------


def _wheel(m: MeshBuilder, hub, radius: float, width: float, colour=TYRE, sides: int = 10) -> None:
    """A solid wheel about ``hub``, its axle along x."""
    x, y, z = hub
    m.use(Part.TYRE, colour)
    m.frustum((x - 0.5 * width, y, z), (x + 0.5 * width, y, z), radius, radius, sides=sides)
    m.use(Part.CHROME, METAL)
    m.frustum((x - 0.5 * width - 0.004, y, z), (x + 0.5 * width + 0.004, y, z), 0.45 * radius, 0.45 * radius, sides=6)


def _deck(m: MeshBuilder, z0: float, z1: float, y0: float, y1: float, half: float, round_ends: float = 0.0) -> None:
    """A flat deck from ``z0`` to ``z1``, its ends rounded by ``round_ends`` [m]."""
    c = min(round_ends, 0.45 * (z1 - z0), 0.9 * half)
    profile = [(z0, -half + c), (z0 + c, -half), (z1 - c, -half), (z1, -half + c), (z1, half - c), (z1 - c, half),
               (z0 + c, half), (z0, half - c)]
    rings = [[np.array([x, y, z]) for z, x in profile] for y in (y0, y1)]
    m.loft(rings)


def _scooter(spec: BoardSpec, m: MeshBuilder, bones: Dict[str, int]) -> Tuple[Wheel, ...]:
    r = spec.wheel_radius
    electric = spec.kind == "e_scooter"
    deck_z0 = -0.5 * spec.length + r + (0.06 if electric else 0.03)
    deck_z1 = deck_z0 + spec.deck_length
    zr, zf = -0.5 * spec.length + r, 0.5 * spec.length - r
    thick = 0.05 if electric else 0.025
    half = 0.5 * spec.deck_width
    m.use(Part.PAINT, spec.paint, bones["body"])
    _deck(m, deck_z0, deck_z1, spec.deck_top - thick, spec.deck_top, half, 0.03)
    m.use(Part.TRIM, GRIP)
    _deck(m, deck_z0 + 0.02, deck_z1 - 0.02, spec.deck_top, spec.deck_top + 0.004, half - 0.008, 0.02)
    # The neck up from the deck to the head of the fork, the fork down to the front wheel, the
    # stem up to the bar (raked back a little), and the bar.
    neck = np.array([0.0, spec.deck_top - 0.01, deck_z1])
    head = np.array([0.0, max(spec.deck_top + 0.12, 2.0 * r + 0.06), zf - 0.03])
    m.use(Part.PAINT, spec.paint)
    m.frustum(neck, head, 0.022 if electric else 0.016, 0.02 if electric else 0.015, sides=6)
    m.use(Part.CHROME, METAL)
    for side in (-1.0, 1.0):
        m.frustum(head + [side * 0.025, 0.0, 0.0], (side * 0.028, r, zf), 0.009, 0.009, sides=4)
    top = np.array([0.0, spec.stem, zf - 0.03 - 0.12 * (spec.stem - head[1])])
    m.use(Part.PAINT if electric else Part.CHROME, spec.paint if electric else METAL)
    m.frustum(head, top, 0.022 if electric else 0.014, 0.02 if electric else 0.013, sides=6)
    m.use(Part.TRIM, GRIP)
    m.frustum(top + [-0.5 * spec.bar, 0.0, 0.0], top + [0.5 * spec.bar, 0.0, 0.0], 0.012, 0.012, sides=5)
    for side in (-1.0, 1.0):
        m.frustum(top + [side * (0.5 * spec.bar - 0.10), 0.0, 0.0], top + [side * (0.5 * spec.bar + 0.005), 0.0, 0.0],
                  0.017, 0.017, sides=6)
    if electric:
        # A lamp on the stem, a display at the bar, a mudguard over the back wheel and a stand.
        m.use(Part.ACCESSORY, (0.92, 0.92, 0.85))
        m.box(head + [0.0, 0.10, 0.03], (0.05, 0.035, 0.02))
        m.use(Part.TRIM, GRIP)
        m.box(top + [0.0, 0.0, -0.01], (0.07, 0.03, 0.05))
        m.use(Part.PAINT, spec.paint)
        rings = []
        for a in np.linspace(0.15, 1.6, 6):
            c, s = math.cos(a), math.sin(a)
            rings.append([np.array([x, r + (r + 0.025) * s, zr - (r + 0.025) * c]) for x in (-0.03, 0.03)]
                         + [np.array([x, r + (r + 0.012) * s, zr - (r + 0.012) * c]) for x in (0.03, -0.03)])
        m.loft(rings)
        m.use(Part.TRIM, GRIP)
        m.frustum((-half, spec.deck_top - thick, deck_z0 + 0.2), (-half - 0.05, 0.01, deck_z0 + 0.12), 0.006, 0.006, sides=3)
    else:
        m.use(Part.ACCESSORY, spec.accent)
        m.box((0.0, r + 0.02, zr - 0.02), (0.04, 0.012, 0.09))          # the brake over the back wheel
        m.use(Part.PAINT, spec.paint)
        m.frustum((0.0, spec.deck_top - thick, deck_z0), (0.0, r, zr), 0.012, 0.012, sides=4)
    wheels = []
    width = 0.05 if electric else 0.025
    for name, z in (("wheel_f", zf), ("wheel_r", zr)):
        m.bone = bones[name]
        _wheel(m, (0.0, r, z), r, width, TYRE if electric or not spec.child else spec.accent)
        wheels.append(Wheel(bones[name], (0.0, r, z), r, name == "wheel_f"))
    m.bone = bones["body"]
    return tuple(wheels)


def _skateboard(spec: BoardSpec, m: MeshBuilder, bones: Dict[str, int]) -> Tuple[Wheel, ...]:
    r = spec.wheel_radius
    half = 0.5 * spec.deck_width
    flat = 0.5 * spec.deck_length - 0.14
    top = spec.deck_top
    # The deck: flat between the trucks, its kicktails turned up at each end.
    m.use(Part.PAINT, spec.paint, bones["body"])
    stations = [(-0.5 * spec.deck_length, top + 0.055), (-flat - 0.06, top + 0.02), (-flat, top), (flat, top),
                (flat + 0.06, top + 0.02), (0.5 * spec.deck_length, top + 0.055)]
    for (z0, y0), (z1, y1) in zip(stations[:-1], stations[1:]):
        rings = [[np.array([x, y + dy, z]) for x, dy in ((-half, -0.012), (half, -0.012), (half, 0.0), (-half, 0.0))]
                 for z, y in ((z0, y0), (z1, y1))]
        m.loft(rings)
    m.use(Part.TRIM, GRIP)
    for (z0, y0), (z1, y1) in zip(stations[:-1], stations[1:]):
        rings = [[np.array([x, y + dy, z]) for x, dy in ((-half + 0.006, 0.0), (half - 0.006, 0.0), (half - 0.006, 0.003),
                                                         (-half + 0.006, 0.003))] for z, y in ((z0, y0), (z1, y1))]
        m.loft(rings)
    wheels = []
    truck_z = flat - 0.02
    for name, z in (("wheel_f", truck_z), ("wheel_r", -truck_z)):
        m.bone = bones["body"]
        m.use(Part.CHROME, METAL)
        m.box((0.0, top - 0.03, z), (0.06, 0.03, 0.05))
        m.frustum((-0.5 * spec.deck_width + 0.01, r, z), (0.5 * spec.deck_width - 0.01, r, z), 0.008, 0.008, sides=4)
        m.bone = bones[name]
        for side in (-1.0, 1.0):
            _wheel(m, (side * (0.5 * spec.deck_width - 0.005), r, z), r, 0.035, spec.accent, sides=8)
        wheels.append(Wheel(bones[name], (0.0, r, z), r, False))
    m.bone = bones["body"]
    return tuple(wheels)


def _onewheel(spec: BoardSpec, m: MeshBuilder, bones: Dict[str, int]) -> Tuple[Wheel, ...]:
    r = spec.wheel_radius
    half = 0.5 * spec.deck_width
    top = spec.deck_top
    # Two footpads either side of one fat tyre, on rails along both sides, a fender over the top.
    for z0, z1 in ((-0.5 * spec.deck_length, -r - 0.02), (r + 0.02, 0.5 * spec.deck_length)):
        m.use(Part.PAINT, spec.paint, bones["body"])
        _deck(m, z0, z1, top - 0.035, top - 0.005, half, 0.04)
        m.use(Part.TRIM, GRIP)
        _deck(m, z0 + 0.01, z1 - 0.01, top - 0.005, top, half - 0.01, 0.03)
    m.use(Part.ACCESSORY, spec.accent)
    for side in (-1.0, 1.0):
        m.box((side * (half + 0.012), top - 0.045, 0.0), (0.022, 0.04, spec.deck_length - 0.04))
    m.use(Part.PAINT, spec.paint)
    rings = []
    for a in np.linspace(0.35, math.pi - 0.35, 7):
        c, s = math.cos(a), math.sin(a)
        rings.append([np.array([x, r + (r + 0.035) * s, (r + 0.035) * c]) for x in (-0.11, 0.11)]
                     + [np.array([x, r + (r + 0.02) * s, (r + 0.02) * c]) for x in (0.11, -0.11)])
    m.loft(rings)
    m.bone = bones["wheel_f"]
    m.use(Part.TYRE, TYRE)
    m.frustum((-0.09, r, 0.0), (0.09, r, 0.0), r, r, sides=14)
    m.use(Part.CHROME, (0.25, 0.25, 0.27))
    m.frustum((-0.093, r, 0.0), (0.093, r, 0.0), 0.55 * r, 0.55 * r, sides=8)
    m.bone = bones["body"]
    return (Wheel(bones["wheel_f"], (0.0, r, 0.0), r, False),)


def build_board(spec: BoardSpec) -> ActorModel:
    """The mesh of ``spec`` standing on its wheels."""
    m = MeshBuilder()
    names = ("body", "wheel_f", "wheel_r")
    bones = {name: k for k, name in enumerate(names)}
    builder = {"kick_scooter": _scooter, "e_scooter": _scooter, "skateboard": _skateboard, "onewheel": _onewheel}[spec.kind]
    wheels = builder(spec, m, bones)
    triangles, parts, bone_of = m.arrays()
    model = ActorModel(kind=spec.kind, triangles=triangles, parts=parts, bones=bone_of, bone_names=names,
                       wheels=wheels, spec=spec)
    model.rig = {"deck": spec.deck_top, "half": 0.5 * spec.deck_length}
    if spec.stem:
        zf = 0.5 * spec.length - spec.wheel_radius
        head_y = max(spec.deck_top + 0.12, 2.0 * spec.wheel_radius + 0.06)
        top_z = zf - 0.03 - 0.12 * (spec.stem - head_y)
        for tag, side in (("grip_l", -1.0), ("grip_r", 1.0)):
            model.anchors[tag] = np.array([side * (0.5 * spec.bar - 0.05), spec.stem, top_z])
    return model


# -- riders ---------------------------------------------------------------------


def build_board_rider(board: ActorModel, person: PersonSpec) -> ActorModel:
    """``board`` with ``person`` stood on it, as one model: the board's bones, then the person's."""
    figure = build_person(person)
    model = merge("board_rider", [board, figure], spec=board.spec)
    model.anchors = dict(board.anchors)
    model.rig = {"board": board, "figure": figure, "person": person}
    return model


def _frame(down: np.ndarray, forward: np.ndarray) -> np.ndarray:
    """Columns: ``down``, the part of ``forward`` square to it, and their cross product."""
    d = down / np.linalg.norm(down)
    f = forward - np.dot(forward, d) * d
    n = np.linalg.norm(f)
    f = f / n if n > 1e-6 else np.array([0.0, 0.0, 1.0])
    return np.column_stack([d, f, np.cross(d, f)])


_REST = _frame(np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0]))


def _aim(direction: np.ndarray, forward: np.ndarray) -> np.ndarray:
    """The turn that takes a limb hanging straight down (facing ahead) to point along ``direction``."""
    return _frame(direction, forward) @ _REST.T


def _limb(origin: np.ndarray, target: np.ndarray, first: float, second: float, hint: np.ndarray):
    """A two-piece limb from ``origin`` reaching for ``target``, its joint pushed towards ``hint``.

    Returns the joint and where the end got to (as near ``target`` as the limb reaches).
    """
    d = target - origin
    dist = float(np.linalg.norm(d))
    u = d / max(dist, 1e-9)
    dist = float(np.clip(dist, abs(first - second) + 1e-4, first + second - 1e-4))
    cos_a = (first ** 2 + dist ** 2 - second ** 2) / (2.0 * first * dist)
    a = math.acos(float(np.clip(cos_a, -1.0, 1.0)))
    n = hint - np.dot(hint, u) * u
    n = n / max(float(np.linalg.norm(n)), 1e-9)
    joint = origin + first * (math.cos(a) * u + math.sin(a) * n)
    return joint, origin + dist * u


def _smooth(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def pose_standing(
    figure: ActorModel,
    root: np.ndarray,
    yaw: float,
    lean: float,
    feet: Dict[str, Tuple[np.ndarray, float]],
    hands: Dict[str, Optional[np.ndarray]],
    look: float = 0.0,
    sway: float = 0.0,
) -> np.ndarray:
    """A person stood with their hips at ``root``, turned ``yaw`` and leaning ``lean`` forward.

    ``feet`` is each foot's ankle and which way it points (a yaw); ``hands`` each hand's grip,
    or None to hold it out a little for balance.  ``look`` turns the head from the chest
    (towards the way they go, when they stand side on).  The pelvis drops if a foot would be
    out of reach of its hip.
    """
    rig = figure.rig
    j = rig["joints"]
    thigh, shin = rig["thigh"], rig["shin"]
    hip_turn = rot_y(yaw) @ rot_z(sway) @ rot_x(0.35 * lean)
    reach = thigh + shin
    root = np.asarray(root, dtype=float).copy()
    for tag in ("l", "r"):
        hip = root + hip_turn @ (j[f"thigh_{tag}"] - j["pelvis"])
        ankle = np.asarray(feet[tag][0], dtype=float)
        gap = float(np.linalg.norm(ankle - hip))
        if gap > 0.985 * reach:
            # Lower the hips (straight down) until the foot is in reach.
            dy = hip[1] - ankle[1]
            flat = math.hypot(*(ankle - hip)[[0, 2]])
            want = math.sqrt(max((0.985 * reach) ** 2 - flat ** 2, 0.0))
            root[1] -= max(dy - want, 0.0)
    out = np.tile(np.eye(4), (len(BONES), 1, 1))
    index = BONES.index
    out[index("pelvis")] = about(hip_turn, root, j["pelvis"])
    chest_turn = hip_turn @ rot_x(0.65 * lean)
    waist = root + hip_turn @ (j["chest"] - j["pelvis"])
    out[index("chest")] = about(chest_turn, waist, j["chest"])
    neck = waist + chest_turn @ (j["head"] - j["chest"])
    out[index("head")] = about(chest_turn @ rot_y(look) @ rot_x(-0.5 * lean), neck, j["head"])
    ahead = hip_turn @ np.array([0.0, 0.0, 1.0])
    for side, tag in ((-1.0, "l"), (1.0, "r")):
        hip = root + hip_turn @ (j[f"thigh_{tag}"] - j["pelvis"])
        ankle_at, foot_yaw = feet[tag]
        knee, ankle = _limb(hip, np.asarray(ankle_at, dtype=float), thigh, shin, ahead)
        out[index(f"thigh_{tag}")] = about(_aim(knee - hip, ahead), hip, j[f"thigh_{tag}"])
        out[index(f"shin_{tag}")] = about(_aim(ankle - knee, ahead), knee, j[f"shin_{tag}"])
        out[index(f"foot_{tag}")] = about(rot_y(foot_yaw), ankle, j[f"foot_{tag}"])
        shoulder = waist + chest_turn @ (j[f"arm_{tag}"] - j["chest"])
        hand = hands.get(tag)
        fore = rig["fore"] + 0.03 * rig["height"]
        if hand is None:
            # Held out a little from the side, the elbow bent: for balance.
            hand = shoulder + chest_turn @ np.array([side * 0.13, -0.50, 0.06]) * (rig["height"] / 1.7)
        elbow_hint = chest_turn @ np.array([side * 0.6, -0.1, -1.0])
        elbow, wrist = _limb(shoulder, np.asarray(hand, dtype=float), rig["upper"], fore, elbow_hint)
        out[index(f"arm_{tag}")] = about(_aim(elbow - shoulder, ahead), shoulder, j[f"arm_{tag}"])
        out[index(f"forearm_{tag}")] = about(_aim(wrist - elbow, ahead), elbow, j[f"forearm_{tag}"])
    return out


def loop_length(spec: BoardSpec, loop: str) -> float:
    """Metres gone in one loop of ``loop``: a whole number of turns of the wheels.

    A push and its glide take about two and a half metres on a scooter or skateboard; the
    gentle rock of riding, about seven.
    """
    want = 2.6 if loop == "kick" else 7.0
    turn = 2.0 * math.pi * spec.wheel_radius
    return max(1, round(want / turn)) * turn


def _wheels(model: ActorModel, spin: float) -> np.ndarray:
    board = model.rig["board"]
    return wheel_pose(board, spin)


def pose_board_rider(model: ActorModel, loop: str = "ride", phase: float = 0.0, spin: bool = False) -> np.ndarray:
    """Bone matrices of a board and its rider ``phase`` of the way through ``loop``.

    The wheels turn with the loop only with ``spin``.  The poses the game bakes leave them
    still: it draws a pose between two baked ones by blending their matrices, and a wheel
    turned far between the two (a small wheel turns many times in a loop) would shrink and
    swell as it went; plain round tyres turning do not show.
    """
    if loop not in LOOPS:
        raise ValueError(f"unknown loop {loop!r}; choose from {LOOPS}")
    spec: BoardSpec = model.spec
    figure = model.rig["figure"]
    rig = figure.rig
    h = rig["height"]
    ankle = rig["ankle"]
    deck = spec.deck_top + ankle + 0.004
    p = phase % 1.0
    powered = spec.kind in POWERED
    if loop == "kick" and powered:
        loop = "ride"
    turns = 0.0 if loop == "stand" or not spin else loop_length(spec, loop) / (2.0 * math.pi * spec.wheel_radius)
    board = _wheels(model, 2.0 * math.pi * turns * p)
    grips = {"l": model.anchors.get("grip_l"), "r": model.anchors.get("grip_r")}
    standing = rig["hip_y"] + 0.012 * h                     # hips above the soles, legs straight
    rock = math.sin(2.0 * math.pi * p)
    # How far a push reaches goes by the rider's size: a child's short legs reach as far as
    # they can without crouching.
    reach = min(max(h / 1.75, 0.6), 1.0)

    if spec.kind in ("kick_scooter", "e_scooter"):
        front = np.array([-0.035, deck, 0.06 if spec.kind == "kick_scooter" else 0.10])
        back = np.array([0.045, deck, -0.16 if spec.kind == "kick_scooter" else -0.12])
        feet = {"l": (front, 0.05), "r": (back, 0.25)}
        yaw, lean, sway = 0.0, 0.10 + (0.06 if spec.child else 0.0), 0.0
        bend = 0.92
        if loop == "kick":
            # The right foot steps off beside the deck, pushes back along the ground and comes back.
            t = p
            down = _smooth((t - 0.08) / 0.17) * (1.0 - _smooth((t - 0.62) / 0.12))
            along = np.interp(t, [0.0, 0.10, 0.25, 0.60, 0.74, 0.92, 1.0],
                              [-0.16, -0.10, 0.12 * reach, -0.42 * reach, -0.40 * reach, -0.18, -0.16])
            out = np.interp(t, [0.0, 0.10, 0.25, 0.70, 0.90, 1.0], [0.045, 0.12, 0.20 * reach, 0.20 * reach, 0.10, 0.045])
            lift = 0.10 * _bump(t, 0.80, 0.14) + 0.06 * _bump(t, 0.14, 0.08)
            y = deck + (ankle - deck) * down + lift
            feet["r"] = (np.array([out, y, along]), 0.10)
            bend = 0.92 - 0.10 * down                     # the standing knee gives to reach the ground
            lean += 0.08 * down
        elif loop == "ride":
            sway = 0.025 * rock
            bend = 0.93 + 0.01 * math.sin(4.0 * math.pi * p)
        else:
            feet["r"] = (np.array([0.24, ankle, -0.05]), 0.30)
            bend = 0.95
        root = np.array([0.0, deck - ankle + bend * standing, -0.02])
        hands = grips
        look = 0.0
    else:
        # Side on: facing the board's right, the left foot towards the nose.
        half = 0.5 * spec.deck_length
        nose = (half - (0.20 if spec.kind == "skateboard" else 0.14), 0.30)
        tail = (-(half - (0.17 if spec.kind == "skateboard" else 0.14)), -0.05)
        yaw = 0.5 * math.pi
        feet = {"l": (np.array([0.0, deck, nose[0]]), yaw + nose[1]), "r": (np.array([0.0, deck, tail[0]]), yaw + tail[1])}
        lean, sway, bend = 0.12, 0.0, 0.88
        look = -1.15
        hands = {"l": None, "r": None}
        if loop == "kick":
            # Turned towards the nose, the back foot off on the toe side, a push along the ground
            # and back up onto the tail.
            t = p
            turned = _smooth(t / 0.15) * (1.0 - _smooth((t - 0.80) / 0.18))
            down = _smooth((t - 0.10) / 0.15) * (1.0 - _smooth((t - 0.60) / 0.14))
            along = np.interp(t, [0.0, 0.12, 0.26, 0.62, 0.78, 0.94, 1.0], [tail[0], tail[0] + 0.12, nose[0] - 0.05,
                                                                              -0.55 * reach, -0.45 * reach, tail[0] - 0.02, tail[0]])
            out = np.interp(t, [0.0, 0.12, 0.26, 0.70, 0.90, 1.0], [0.0, 0.10, 0.20 * reach, 0.20 * reach, 0.06, 0.0])
            lift = 0.10 * _bump(t, 0.80, 0.14) + 0.05 * _bump(t, 0.14, 0.08)
            y = deck + (ankle - deck) * down + lift
            yaw = 0.5 * math.pi - 1.05 * turned
            feet["l"] = (feet["l"][0], 0.5 * math.pi + nose[1] - 1.2 * turned)
            feet["r"] = (np.array([out, y, along]), yaw + tail[1] - 0.3 * turned)
            look = -1.15 * (1.0 - turned)
            bend = 0.88 - 0.10 * down
            lean += 0.06 * turned
        elif loop == "ride":
            sway = 0.0
            lean = 0.12 + 0.03 * rock
            bend = 0.88 + 0.015 * math.sin(4.0 * math.pi * p)
        else:
            yaw = 0.5 * math.pi - 0.9
            feet["l"] = (feet["l"][0], 0.5 * math.pi + nose[1] - 1.0)
            feet["r"] = (np.array([0.22, ankle, -0.10]), yaw)
            look = -0.25
            bend = 0.95
        root = np.array([0.0, deck - ankle + bend * standing, 0.0])
    person = pose_standing(figure, root, yaw, lean, feet, hands, look, sway)
    return np.concatenate([board, person])


def _bump(p: float, centre: float, width: float) -> float:
    d = (p - centre + 0.5) % 1.0 - 0.5
    return 0.5 * (1.0 + math.cos(math.pi * d / width)) if abs(d) < width else 0.0


def random_board_rider(seed: int, kind: Optional[str] = None) -> Tuple[BoardSpec, PersonSpec]:
    """Someone and the board they ride: children on smaller ones, now and then."""
    rng = _rng(seed, "board_rider")
    if kind is None:
        kind = str(rng.choice(BOARD_KINDS, p=[0.30, 0.38, 0.20, 0.12]))
    spec = random_board_spec(int(rng.integers(1 << 30)), kind)
    if spec.child:
        age = "child"
    else:
        shares = [0.45, 0.55, 0.0] if kind == "skateboard" else [0.15, 0.80, 0.05]
        age = str(rng.choice(["teen", "adult", "elder"], p=shares))
    person = random_person_spec(int(rng.integers(1 << 30)), age, rider=True)
    if kind in ("skateboard", "kick_scooter") and person.headwear == "helmet" and not spec.child and rng.random() < 0.6:
        from dataclasses import replace

        person = replace(person, headwear="none")
    return spec, person


__all__ = [
    "BOARD_KINDS", "BoardSpec", "LOOPS", "POWERED", "SIDE_ON", "build_board", "build_board_rider", "loop_length",
    "pose_board_rider", "pose_standing", "random_board_rider", "random_board_spec",
]

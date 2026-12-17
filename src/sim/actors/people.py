"""People for traffic: a random person from a seed, the mesh, and how they move.

    spec = random_person_spec(7)                 # height, build, clothes, how they walk
    model = build_person(spec)                   # an ActorModel of 13 bones
    model.posed(pose_person(model, "walk", 0.3)) # a third of the way through a stride
    cycle_rate(model, "walk", 1.4)               # strides per second at 1.4 m/s

    rider = build_rider(build_vehicle(bike_spec), spec)     # on a bicycle or motorcycle
    rider.posed(pose_rider(rider, crank_angle=1.0))

A figure is a handful of stiff pieces (pelvis, chest, head, two-piece arms,
legs with feet), each moved by one bone, so that a walk is thirteen matrices
and the same mesh serves every pose.  A stride runs from phase 0 (left heel
down) to 1; the body is set on the ground by whichever foot is lowest, so the
feet neither sink nor float.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .mesh import ActorModel, MeshBuilder, Part, about, merge, rot_x, rot_y, rot_z, wheel_pose
from .vehicles import VehicleSpec, pedal_pose, pedal_positions, random_vehicle_spec

RGB = Tuple[float, float, float]

BONES = ("pelvis", "chest", "head", "thigh_l", "shin_l", "foot_l", "thigh_r", "shin_r", "foot_r",
         "arm_l", "forearm_l", "arm_r", "forearm_r")
GAITS = ("stand", "walk", "run")

SKINS = ((0.96, 0.80, 0.69), (0.92, 0.72, 0.58), (0.85, 0.64, 0.48), (0.76, 0.55, 0.38), (0.63, 0.43, 0.29),
         (0.50, 0.33, 0.22), (0.38, 0.25, 0.17), (0.27, 0.18, 0.13))
HAIRS = ((0.05, 0.04, 0.04), (0.16, 0.10, 0.06), (0.30, 0.19, 0.10), (0.48, 0.33, 0.16), (0.78, 0.63, 0.35),
         (0.55, 0.20, 0.08))
GREYS = ((0.55, 0.55, 0.55), (0.80, 0.80, 0.79), (0.92, 0.92, 0.90))
MUTED = ((0.07, 0.07, 0.08), (0.10, 0.13, 0.25), (0.33, 0.34, 0.36), (0.22, 0.33, 0.52), (0.62, 0.56, 0.43),
         (0.88, 0.88, 0.86), (0.28, 0.33, 0.20), (0.40, 0.12, 0.14), (0.55, 0.57, 0.60), (0.30, 0.22, 0.16))
BRIGHT = ((0.80, 0.12, 0.10), (0.93, 0.78, 0.12), (0.08, 0.55, 0.55), (0.90, 0.40, 0.60), (0.95, 0.50, 0.08),
          (0.20, 0.60, 0.25), (0.35, 0.25, 0.70), (0.15, 0.45, 0.85))
DENIM = ((0.16, 0.24, 0.42), (0.25, 0.36, 0.55), (0.08, 0.10, 0.18), (0.42, 0.52, 0.66))
HI_VIS = ((0.80, 0.95, 0.10), (0.98, 0.50, 0.05))
SHOES = ((0.06, 0.06, 0.07), (0.90, 0.90, 0.88), (0.30, 0.20, 0.12), (0.45, 0.45, 0.47), (0.70, 0.12, 0.10))


@dataclass(frozen=True)
class PersonSpec:
    """One person: their body, what they wear and carry, and how they move.

    ``build`` is how broad they are for their height (1 is average).  The
    gait knobs change the same walk from person to person: ``stride`` and
    ``arm_swing`` scale it, ``bounce`` lifts each step, ``stoop`` leans them
    forward, ``limp`` shortens one leg's swing and ``sway`` rocks them from
    side to side (a lot of it reads as drunk).  ``walk_speed`` is what they
    settle at left alone [m/s].
    """

    seed: int
    age: str                    # "child", "teen", "adult" or "elder"
    height: float
    build: float
    shoulders: float            # width of the shoulders against the average
    hips: float
    head: float                 # head height as a share of body height
    skin: RGB
    hair: RGB
    hair_style: str             # "bald", "short", "long", "bun"
    headwear: str               # "none", "cap", "beanie", "hat", "hood", "helmet"
    top: RGB
    top_style: str              # "tshirt", "long", "jacket", "coat", "hi_vis"
    bottom: RGB
    bottom_style: str           # "trousers", "shorts", "skirt", "dress"
    shoes: RGB
    accessory: RGB
    accessories: Tuple[str, ...] = ()     # "backpack", "bag", "phone"
    walk_speed: float = 1.35
    stride: float = 1.0
    arm_swing: float = 1.0
    bounce: float = 1.0
    stoop: float = 0.0
    limp: float = 0.0
    sway: float = 0.0


def _rng(seed: int, tag: str) -> np.random.Generator:
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, zlib.crc32(tag.encode())])


def _shade(rng, colour: Sequence[float]) -> RGB:
    gain = float(rng.uniform(0.82, 1.12))
    return tuple(float(np.clip(c * gain + t, 0.02, 0.97)) for c, t in zip(colour, rng.normal(0.0, 0.02, 3)))


def _cloth(rng, bright: float = 0.22) -> RGB:
    table = BRIGHT if rng.random() < bright else MUTED
    return _shade(rng, table[int(rng.integers(len(table)))])


def random_person_spec(seed: int, age: Optional[str] = None, *, rider: bool = False) -> PersonSpec:
    """The person of ``seed``.  ``rider`` dresses them for a bike (helmet likely, nothing in the hands)."""
    rng = _rng(seed, "person")
    if age is None:
        age = str(rng.choice(["child", "teen", "adult", "elder"], p=[0.08, 0.09, 0.67, 0.16]))
    if age == "child":
        height = float(rng.uniform(1.02, 1.42))
        head = 0.19 - 0.09 * (height - 1.0)
    elif age == "teen":
        height, head = float(rng.uniform(1.45, 1.80)), 0.14
    else:
        height = float(np.clip(rng.normal(1.71 if age == "adult" else 1.66, 0.085), 1.48, 2.02))
        head = 0.13
    build = float(np.clip(rng.lognormal(0.0, 0.14) * (0.92 if age in ("child", "teen") else 1.0), 0.78, 1.55))
    shoulders = float(rng.uniform(0.90, 1.14))
    hips = float(rng.uniform(0.92, 1.12))

    skin = _shade(rng, SKINS[int(rng.integers(len(SKINS)))])
    grey = age == "elder" and rng.random() < 0.8
    hair = _shade(rng, (GREYS if grey else HAIRS)[int(rng.integers(len(GREYS if grey else HAIRS)))])
    hair_style = str(rng.choice(["bald", "short", "long", "bun"],
                                p=[0.12, 0.48, 0.30, 0.10] if age in ("adult", "elder") else [0.0, 0.55, 0.38, 0.07]))
    headwear = str(rng.choice(["none", "cap", "beanie", "hat", "hood"], p=[0.66, 0.13, 0.09, 0.04, 0.08]))
    top_style = str(rng.choice(["tshirt", "long", "jacket", "coat", "hi_vis"], p=[0.30, 0.25, 0.27, 0.13, 0.05]))
    bottom_style = str(rng.choice(["trousers", "shorts", "skirt", "dress"], p=[0.66, 0.17, 0.10, 0.07]))
    if top_style == "coat" and bottom_style == "dress":
        bottom_style = "trousers"
    top = _shade(rng, HI_VIS[int(rng.integers(2))]) if top_style == "hi_vis" else _cloth(rng, 0.28)
    bottom = _shade(rng, DENIM[int(rng.integers(len(DENIM)))]) if (bottom_style == "trousers" and rng.random() < 0.45) else _cloth(rng, 0.10)
    if bottom_style == "dress":
        top = bottom = _cloth(rng, 0.45)
    if headwear == "hood" and top_style not in ("jacket", "coat", "long"):
        top_style = "jacket"

    carried = []
    if rng.random() < (0.45 if age == "teen" else 0.2):
        carried.append("backpack")
    if not rider:
        if rng.random() < 0.17:
            carried.append("bag")
        if age != "child" and rng.random() < 0.14:
            carried.append("phone")
    else:
        headwear = "helmet" if rng.random() < 0.75 else headwear
        if bottom_style in ("skirt", "dress"):
            bottom_style = "trousers"
        if top_style == "coat":
            top_style = "jacket"

    base = {"child": 1.15, "teen": 1.4, "adult": 1.38, "elder": 1.08}[age]
    speed = float(np.clip(rng.normal(base, 0.17) * (height / 1.7) ** 0.4 * (0.9 if "phone" in carried else 1.0), 0.6, 2.0))
    return PersonSpec(
        seed=seed, age=age, height=height, build=build, shoulders=shoulders, hips=hips, head=head, skin=skin, hair=hair,
        hair_style=hair_style, headwear=headwear, top=top, top_style=top_style, bottom=bottom,
        bottom_style=bottom_style, shoes=_shade(rng, SHOES[int(rng.integers(len(SHOES)))]),
        accessory=_cloth(rng, 0.4), accessories=tuple(carried), walk_speed=speed,
        stride=float(rng.uniform(0.86, 1.15)), arm_swing=float(rng.uniform(0.35, 1.5)),
        bounce=float(rng.uniform(0.5, 1.6)),
        stoop=float(rng.uniform(0.08, 0.32)) if age == "elder" else float(max(0.0, rng.normal(0.02, 0.04))),
        limp=float(rng.uniform(0.25, 0.7)) if rng.random() < (0.15 if age == "elder" else 0.03) else 0.0,
        sway=float(rng.uniform(0.3, 1.0)) if rng.random() < 0.03 else float(rng.uniform(0.0, 0.12)),
    )


def random_group(seed: int) -> List[Tuple[PersonSpec, Tuple[float, float]]]:
    """People who walk together: each with where they keep to, ``(right, forward)`` of the group's middle [m].

    They share the pace of the slowest; a family has children beside adults.
    """
    rng = _rng(seed, "group")
    kind = str(rng.choice(["pair", "family", "friends", "school"], p=[0.45, 0.25, 0.22, 0.08]))
    if kind == "pair":
        ages = ["adult", "adult"] if rng.random() < 0.8 else ["elder", "elder"]
    elif kind == "family":
        ages = ["adult"] * int(rng.integers(1, 3)) + ["child"] * int(rng.integers(1, 4))
    elif kind == "friends":
        ages = [str(rng.choice(["teen", "adult"]))] * int(rng.integers(3, 6))
    else:
        ages = ["adult"] + ["child"] * int(rng.integers(4, 9))
    people = [random_person_spec(int(rng.integers(1 << 30)), age) for age in ages]
    out = []
    per_row = 2 if kind in ("school", "pair") or len(people) < 4 else 3
    for i, person in enumerate(people):
        row, col = divmod(i, per_row)
        across = (col - 0.5 * (min(per_row, len(people) - row * per_row) - 1)) * float(rng.uniform(0.62, 0.8))
        out.append((person, (across + float(rng.normal(0.0, 0.05)), -row * float(rng.uniform(0.8, 1.1)) + float(rng.normal(0.0, 0.08)))))
    return out


# -- the figure -----------------------------------------------------------------


def _oct(y: float, half_w: float, half_d: float, z: float = 0.0) -> List[np.ndarray]:
    """An eight-sided cross-section of a torso at height ``y``."""
    cw, cd = 0.62 * half_w, 0.5 * half_d
    return [np.array([x, y, z + dz]) for x, dz in ((cw, half_d), (half_w, cd), (half_w, -cd), (cw, -half_d),
                                                   (-cw, -half_d), (-half_w, -cd), (-half_w, cd), (-cw, half_d))]


def build_person(spec: PersonSpec) -> ActorModel:
    """The figure of ``spec`` standing at rest, arms by its sides."""
    h, b = spec.height, spec.build
    child = spec.age == "child"
    hip_y = (0.50 if child else 0.53) * h
    ankle_y = 0.04 * h
    thigh = shin = 0.5 * (hip_y - ankle_y)
    head_h = spec.head * h
    shoulder_y = h - head_h - 0.045 * h
    waist_y = hip_y + 0.08 * h
    neck_y = shoulder_y + 0.015 * h
    hip_w = 0.086 * h * spec.hips * (0.85 + 0.15 * b)
    waist_w = 0.074 * h * (0.55 + 0.45 * b) * (0.9 + 0.1 * spec.hips)
    chest_w = 0.094 * h * spec.shoulders * (0.8 + 0.2 * b)
    shoulder_w = 0.108 * h * spec.shoulders
    depth = 0.052 * h * (0.45 + 0.55 * b)
    belly = depth * (1.0 + 0.9 * max(0.0, b - 1.0))
    upper, fore = 0.168 * h, 0.148 * h
    arm_r, leg_r = 0.024 * h * (0.7 + 0.3 * b), 0.043 * h * (0.6 + 0.4 * b)
    hip_x = 0.5 * hip_w + 0.008 * h
    shoulder_x = shoulder_w + 0.6 * arm_r

    joints = {
        "pelvis": np.array([0.0, hip_y, 0.0]), "chest": np.array([0.0, waist_y, 0.0]),
        "head": np.array([0.0, neck_y, 0.0]),
    }
    for side, tag in ((-1.0, "l"), (1.0, "r")):
        joints[f"thigh_{tag}"] = np.array([side * hip_x, hip_y, 0.0])
        joints[f"shin_{tag}"] = np.array([side * hip_x, hip_y - thigh, 0.0])
        joints[f"foot_{tag}"] = np.array([side * hip_x, ankle_y, 0.0])
        joints[f"arm_{tag}"] = np.array([side * shoulder_x, shoulder_y - 0.012 * h, 0.0])
        joints[f"forearm_{tag}"] = np.array([side * shoulder_x, shoulder_y - 0.012 * h - upper, 0.0])

    m = MeshBuilder()
    bone = BONES.index
    long_sleeves = spec.top_style in ("long", "jacket", "coat", "hi_vis")
    legs_covered = spec.bottom_style == "trousers"
    top_part = (Part.TOP, spec.top)
    skin = (Part.SKIN, spec.skin)

    # Pelvis and chest.
    m.use(Part.BOTTOM if spec.bottom_style != "dress" else Part.TOP, spec.bottom, bone("pelvis"))
    m.loft([_oct(hip_y - 0.035 * h, 0.9 * hip_w, 0.9 * depth), _oct(hip_y + 0.02 * h, hip_w, max(depth, 0.9 * belly)),
            _oct(waist_y, waist_w, belly)])
    m.use(*top_part, bone("chest"))
    m.loft([_oct(waist_y - 0.012 * h, 1.03 * waist_w, 1.03 * belly), _oct(waist_y + 0.09 * h, chest_w, 1.08 * depth, 0.004 * h),
            _oct(shoulder_y - 0.02 * h, shoulder_w, 0.95 * depth), _oct(shoulder_y + 0.012 * h, 0.72 * shoulder_w, 0.75 * depth)])
    m.use(*skin).frustum((0.0, shoulder_y, 0.0), (0.0, neck_y + 0.03 * h, 0.005 * h), 0.028 * h, 0.026 * h, sides=6)
    if spec.top_style == "hi_vis":
        m.use(Part.ACCESSORY, (0.78, 0.78, 0.76))
        y = waist_y + 0.05 * h
        m.loft([_oct(y, 1.06 * chest_w, 1.14 * depth), _oct(y + 0.022 * h, 1.06 * chest_w, 1.14 * depth)])
    if spec.top_style == "coat" or spec.bottom_style in ("skirt", "dress"):
        long = spec.top_style == "coat"
        hem = hip_y - (0.20 if long else 0.13 + 0.17 * ((spec.seed * 7919) % 100) / 99.0) * h
        flare = 1.15 if long else 1.45
        m.use(Part.TOP if long else Part.BOTTOM, spec.top if long else spec.bottom, bone("pelvis"))
        m.loft([_oct(hem, flare * hip_w, flare * depth), _oct(hip_y + 0.02 * h, 1.06 * hip_w, 1.08 * max(depth, belly)),
                _oct(waist_y, 1.05 * waist_w, 1.05 * belly)])
    if "backpack" in spec.accessories:
        m.use(Part.ACCESSORY, spec.accessory, bone("chest"))
        m.box((0.0, waist_y + 0.115 * h, -(depth + 0.035 * h)), (1.5 * chest_w, 0.21 * h, 0.07 * h))

    # Head, hair and what is worn on it.
    rh = 0.5 * head_h
    centre = np.array([0.0, h - rh, 0.012 * h])
    m.use(*skin, bone("head")).ellipsoid(centre, (0.74 * rh, rh, 0.84 * rh), slices=8, stacks=4, lowest=-0.92)
    m.ellipsoid(centre - [0.0, 0.5 * rh, 0.0], (0.6 * rh, 0.62 * rh, 0.7 * rh), slices=8, stacks=2, lowest=-0.9)
    cover = (0.8 * rh, 1.04 * rh, 0.9 * rh)
    back = centre + np.array([0.0, 0.06 * rh, -0.14 * rh])
    if spec.hair_style != "bald":
        m.use(Part.HAIR, spec.hair)
        m.ellipsoid(back, cover, slices=8, stacks=3, lowest=-0.15)
        if spec.hair_style == "long":
            m.loft([_oct(shoulder_y - 0.04 * h, 0.62 * rh, 0.2 * rh, -0.62 * rh), _oct(h - 1.1 * rh, 0.80 * rh, 0.34 * rh, -0.55 * rh),
                    _oct(h - 0.5 * rh, 0.72 * rh, 0.3 * rh, -0.62 * rh)])
        elif spec.hair_style == "bun":
            m.ellipsoid(centre + [0.0, 0.55 * rh, -0.8 * rh], (0.36 * rh, 0.36 * rh, 0.36 * rh), slices=6, stacks=3)
    wear = spec.headwear
    if wear == "cap":
        m.use(Part.ACCESSORY, spec.accessory)
        m.ellipsoid(back + [0.0, 0.03 * rh, 0.05 * rh], (0.84 * rh, 1.07 * rh, 0.95 * rh), slices=8, stacks=3, lowest=0.25)
        m.box(centre + [0.0, 0.34 * rh, 1.05 * rh], (1.0 * rh, 0.05 * rh, 0.7 * rh))
    elif wear in ("beanie", "hood", "helmet"):
        scale = {"beanie": 1.05, "hood": 1.12, "helmet": 1.22}[wear]
        low = {"beanie": 0.12, "hood": -0.55, "helmet": 0.0}[wear]
        m.use(Part.TOP if wear == "hood" else Part.ACCESSORY, spec.top if wear == "hood" else spec.accessory)
        m.ellipsoid(back + [0.0, 0.02 * rh, 0.06 * rh if wear == "helmet" else 0.0],
                    tuple(scale * c for c in cover), slices=8, stacks=3, lowest=low)
    elif wear == "hat":
        m.use(Part.ACCESSORY, spec.accessory)
        m.frustum(centre + [0.0, 0.42 * rh, 0.0], centre + [0.0, 0.50 * rh, 0.0], 1.5 * rh, 1.5 * rh, sides=10)
        m.frustum(centre + [0.0, 0.50 * rh, 0.0], centre + [0.0, 1.2 * rh, 0.0], 0.82 * rh, 0.74 * rh, sides=8)

    # Arms and legs.
    for side, tag in ((-1.0, "l"), (1.0, "r")):
        sx, hx = side * shoulder_x, side * hip_x
        top_y = joints[f"arm_{tag}"][1]
        m.use(*top_part, bone(f"arm_{tag}"))
        if spec.top_style == "tshirt":
            m.frustum((sx, top_y + 0.01 * h, 0.0), (sx, top_y - 0.45 * upper, 0.0), 1.2 * arm_r, 1.15 * arm_r)
            m.use(*skin).frustum((sx, top_y - 0.45 * upper, 0.0), (sx, top_y - upper, 0.0), arm_r, 0.9 * arm_r)
        else:
            m.frustum((sx, top_y + 0.01 * h, 0.0), (sx, top_y - upper, 0.0), 1.2 * arm_r, 1.0 * arm_r)
        elbow_y = top_y - upper
        m.use(*(top_part if long_sleeves else skin), bone(f"forearm_{tag}"))
        m.frustum((sx, elbow_y + 0.01 * h, 0.0), (sx, elbow_y - fore, 0.0), 0.95 * arm_r, 0.72 * arm_r)
        m.use(*skin).box((sx, elbow_y - fore - 0.026 * h, 0.004 * h), (0.022 * h, 0.055 * h, 0.036 * h))
        if "bag" in spec.accessories and tag == "r":
            m.use(Part.ACCESSORY, spec.accessory)
            m.box((sx + side * 0.02 * h, elbow_y - fore - 0.13 * h, 0.0), (0.05 * h, 0.14 * h, 0.2 * h))
        if "phone" in spec.accessories and tag == "r":
            m.use(Part.ACCESSORY, (0.05, 0.05, 0.06))
            m.box((sx, elbow_y - fore - 0.055 * h, 0.022 * h), (0.045 * h, 0.085 * h, 0.008 * h))

        skirted = spec.bottom_style in ("skirt", "dress")
        m.use(*((Part.BOTTOM, spec.bottom) if not skirted else skin), bone(f"thigh_{tag}"))
        m.frustum((hx, hip_y + 0.01 * h, 0.0), (hx, hip_y - thigh, 0.0), leg_r, 0.74 * leg_r)
        m.use(*((Part.BOTTOM, spec.bottom) if legs_covered else skin), bone(f"shin_{tag}"))
        m.frustum((hx, hip_y - thigh + 0.01 * h, 0.0), (hx, ankle_y, 0.0), 0.72 * leg_r, 0.48 * leg_r)
        m.use(Part.SHOES, spec.shoes, bone(f"foot_{tag}"))
        m.wedge([(-0.045 * h, 0.0), (-0.045 * h, 1.15 * ankle_y), (0.03 * h, 1.15 * ankle_y), (0.105 * h, 0.45 * ankle_y),
                 (0.105 * h, 0.0)], [0.022 * h, 0.022 * h, 0.026 * h, 0.027 * h, 0.027 * h])
    triangles, parts, bones = m.arrays()
    # The feet were drawn on the centre line: move each out under its ankle.
    for tag, side in (("l", -1.0), ("r", 1.0)):
        feet = bones == bone(f"foot_{tag}")
        triangles[feet, 0] += side * hip_x

    rig = {
        "joints": joints, "thigh": thigh, "shin": shin, "upper": upper, "fore": fore, "ankle": ankle_y,
        "hip_y": hip_y, "heel": -0.045 * h, "toe": 0.105 * h, "height": h,
    }
    return ActorModel(kind="person", triangles=triangles, parts=parts, bones=bones, bone_names=BONES, rig=rig, spec=spec)


# -- poses ----------------------------------------------------------------------


def _bump(p: float, centre: float, width: float) -> float:
    """A smooth hump of height 1 around ``centre`` of a cycle that wraps at 1."""
    d = (p - centre + 0.5) % 1.0 - 0.5
    return 0.5 * (1.0 + math.cos(math.pi * d / width)) if abs(d) < width else 0.0


def _direction(forward: float) -> np.ndarray:
    """Where a limb hanging straight down points once swung ``forward`` [rad]."""
    return np.array([0.0, -math.cos(forward), math.sin(forward)])


def _figure(
    rig: Dict[str, object],
    root: np.ndarray,
    root_turn: np.ndarray,
    chest_turn: np.ndarray,
    head_turn: np.ndarray,
    legs: Dict[str, Tuple[float, float, float]],
    arms: Dict[str, Tuple[float, float, float]],
    straddle: float = 0.0,
) -> Tuple[np.ndarray, float]:
    """Bone matrices of a figure and the height of its lowest sole.

    ``legs`` gives each side's thigh, shin and foot angles and ``arms`` each
    side's upper arm and forearm angles and how far the arm is held out, all
    measured forward from hanging straight down [rad].  ``straddle`` moves
    each leg that far out from the hip, for sitting astride something.
    """
    j = rig["joints"]
    out = np.tile(np.eye(4), (len(BONES), 1, 1))
    index = BONES.index
    out[index("pelvis")] = about(root_turn, root, j["pelvis"])
    waist = root + root_turn @ (j["chest"] - j["pelvis"])
    chest = root_turn @ chest_turn
    out[index("chest")] = about(chest, waist, j["chest"])
    neck = waist + chest @ (j["head"] - j["chest"])
    out[index("head")] = about(chest @ head_turn, neck, j["head"])
    lowest = math.inf
    for side, tag in ((-1.0, "l"), (1.0, "r")):
        thigh, shin, foot = legs[tag]
        hip = root + root_turn @ (j[f"thigh_{tag}"] - j["pelvis"]) + np.array([side * straddle, 0.0, 0.0])
        knee = hip + rig["thigh"] * _direction(thigh)
        ankle = knee + rig["shin"] * _direction(shin)
        out[index(f"thigh_{tag}")] = about(rot_x(-thigh), hip, j[f"thigh_{tag}"])
        out[index(f"shin_{tag}")] = about(rot_x(-shin), knee, j[f"shin_{tag}"])
        turn = rot_x(-foot)
        out[index(f"foot_{tag}")] = about(turn, ankle, j[f"foot_{tag}"])
        for z in (rig["heel"], rig["toe"]):
            lowest = min(lowest, float((ankle + turn @ np.array([0.0, -rig["ankle"], z]))[1]))

        upper, fore, held_out = arms[tag]
        shoulder = waist + chest @ (j[f"arm_{tag}"] - j["chest"])
        spread = rot_z(side * held_out)
        upper_turn, fore_turn = rot_x(-upper) @ spread, rot_x(-fore) @ spread
        elbow = shoulder + upper_turn @ np.array([0.0, -rig["upper"], 0.0])
        out[index(f"arm_{tag}")] = about(upper_turn, shoulder, j[f"arm_{tag}"])
        out[index(f"forearm_{tag}")] = about(fore_turn, elbow, j[f"forearm_{tag}"])
    return out, lowest


def stride_length(model: ActorModel, gait: str, speed: float) -> float:
    """Ground covered in one full stride (two steps) at ``speed`` [m]."""
    spec: PersonSpec = model.spec
    leg = model.rig["hip_y"]
    if gait == "run":
        cadence = 2.75 * (0.9 / leg) ** 0.5 * (speed / 3.2) ** 0.15           # steps per second
    else:
        cadence = 1.85 * (0.9 / leg) ** 0.5 * (max(speed, 0.2) / 1.35) ** 0.45
    return max(0.2, 2.0 * speed / cadence * spec.stride)


def cycle_rate(model: ActorModel, gait: str, speed: float) -> float:
    """Strides per second at ``speed``: how fast to advance the phase so the feet do not slide."""
    if gait == "stand" or speed <= 0.0:
        return 0.0
    return speed / stride_length(model, gait, speed)


def gait_for(model: ActorModel, speed: float) -> str:
    """Whether a person moving at ``speed`` stands, walks or runs."""
    if speed < 0.15:
        return "stand"
    return "run" if speed > 1.75 * model.spec.walk_speed + 0.2 else "walk"


def pose_person(model: ActorModel, gait: str = "stand", phase: float = 0.0, speed: Optional[float] = None) -> np.ndarray:
    """The ``(13, 4, 4)`` bone matrices of a person at ``phase`` of a stride.

    ``speed`` sets how long the stride is (the person's own walking pace, or
    three times it for a run, when left out).
    """
    spec: PersonSpec = model.spec
    rig = model.rig
    if gait not in GAITS:
        raise ValueError(f"unknown gait {gait!r}; choose from {GAITS}")
    phone = "phone" in spec.accessories
    bag = "bag" in spec.accessories
    held = 0.09 + 0.05 * max(0.0, spec.build - 1.0)
    sway = spec.sway * 0.10 * math.sin(2.0 * math.pi * phase)
    root = np.array(rig["joints"]["pelvis"], dtype=float)
    lift = 0.0

    if gait == "stand":
        idle = 0.012 * math.sin(2.0 * math.pi * phase)
        legs = {"l": (0.02, 0.0, 0.0), "r": (-0.02, -0.02, 0.0)}
        arms = {"l": (0.03 + idle, 0.16 + idle, held), "r": (0.03 - idle, 0.16 - idle, held)}
        lean, twist = spec.stoop, 0.0
        roll = sway + 0.01 * math.sin(2.0 * math.pi * phase)
    else:
        running = gait == "run"
        if speed is None:
            speed = spec.walk_speed * (3.0 if running else 1.0)
        leg = rig["thigh"] + rig["shin"]
        if running:
            # Much of a running stride is flown, so the legs sweep less than its length suggests.
            swing = min(0.66, 0.36 + 0.06 * speed) * min(1.15, spec.stride)
        else:
            swing = math.asin(min(0.9, stride_length(model, gait, speed) / (4.0 * leg)))
        # The thigh leads the foot: it is already coming forward when the toe leaves the ground.
        lead = 0.10 if running else 0.06
        legs, arms = {}, {}
        for tag, offset in (("l", 0.0), ("r", 0.5)):
            p = (phase + offset) % 1.0
            c = math.cos(2.0 * math.pi * (p + lead))
            reach = swing * (1.0 - (spec.limp if tag == "r" else 0.0))
            if running:
                thigh = reach * c + 0.22
                flex = 0.28 + 1.60 * _bump(p, 0.62, 0.30) + 0.35 * _bump(p, 0.12, 0.14)
                foot = 0.20 * _bump(p, 0.97, 0.10) - 0.80 * _bump(p, 0.38, 0.16)
            else:
                thigh = reach * c + 0.04
                flex = 0.05 + (0.95 + 0.25 * spec.bounce) * _bump(p, 0.70, 0.23) + 0.22 * spec.bounce * _bump(p, 0.12, 0.13)
                foot = 0.28 * _bump(p, 0.98, 0.09) - 0.55 * _bump(p, 0.51, 0.13)
            legs[tag] = (thigh, thigh - flex, foot)
            # Each arm swings against the leg on its own side.
            back = -c * swing * spec.arm_swing * (1.15 if running else 0.85)
            bend = (1.45 if running else 0.18 + 0.30 * max(0.0, -c) * spec.arm_swing)
            arms[tag] = (back + (0.1 if running else 0.0), back + bend, held)
        lean = spec.stoop + (0.14 + 0.02 * speed if running else 0.025 * speed)
        twist = -0.09 * math.cos(2.0 * math.pi * phase) * min(1.5, spec.arm_swing) * (1.4 if running else 1.0)
        roll = sway + 0.02 * math.sin(2.0 * math.pi * phase)
        if running:
            lift = 0.035 * spec.height * spec.bounce * (_bump(phase, 0.45, 0.17) + _bump(phase, 0.95, 0.17))

    head = rot_x(-0.6 * lean)
    if phone:
        arms["r"] = (0.25, 1.95, held)
        head = rot_x(0.42 - 0.6 * lean)
    if bag and not phone:
        arms["r"] = (0.25 * arms["r"][0], 0.25 * arms["r"][0] + 0.1, held + 0.06)
    root_turn = rot_z(roll) @ rot_x(0.35 * lean)
    matrices, lowest = _figure(rig, root, root_turn, rot_y(twist) @ rot_x(0.65 * lean), head, legs, arms)
    matrices[:, 1, 3] += lift - lowest
    return matrices


# -- riding ---------------------------------------------------------------------


def _reach(origin: np.ndarray, target: np.ndarray, first: float, second: float, bend: float) -> Tuple[float, float]:
    """Angles of a two-piece limb from ``origin`` whose end reaches ``target``.

    Both are measured forward from straight down; ``bend`` is +1 for a knee
    (the joint goes forward) and -1 for an elbow.
    """
    dy, dz = float(target[1] - origin[1]), float(target[2] - origin[2])
    distance = float(np.clip(math.hypot(dy, dz), abs(first - second) + 1e-4, first + second - 1e-4))
    towards = math.atan2(dz, -dy)
    inner = math.acos(np.clip((first ** 2 + distance ** 2 - second ** 2) / (2.0 * first * distance), -1.0, 1.0))
    a = towards + bend * inner
    joint = np.array([origin[1] - first * math.cos(a), origin[2] + first * math.sin(a)])
    b = math.atan2(float(origin[2] + distance * math.sin(towards)) - joint[1],
                   -(float(origin[1] - distance * math.cos(towards)) - joint[0]))
    return a, b


def pose_seated(model: ActorModel, seat, grips: Dict[str, np.ndarray], feet: Dict[str, np.ndarray], lean: float,
                straddle: float = 0.0) -> np.ndarray:
    """A person sat at ``seat``, leaning ``lean`` forward, hands on ``grips`` and feet on ``feet``.

    ``grips`` and ``feet`` are keyed ``"l"`` and ``"r"``; all of it in the
    frame of whatever they are sat on.
    """
    rig = model.rig
    j = rig["joints"]
    root = np.asarray(seat, dtype=float) + np.array([0.0, 0.045 * rig["height"], 0.0])
    arm = rig["upper"] + rig["fore"] + 0.03 * rig["height"]
    hand = np.asarray(grips["r"], dtype=float)
    # Lean further forward than asked if that is what it takes to reach the grips.
    for _ in range(16):
        root_turn = rot_x(0.4 * lean)
        chest_turn = rot_x(0.6 * lean)
        chest = root_turn @ chest_turn
        waist = root + root_turn @ (j["chest"] - j["pelvis"])
        shoulder = waist + chest @ (j["arm_r"] - j["chest"])
        if math.hypot(hand[1] - shoulder[1], hand[2] - shoulder[2]) <= 0.97 * arm:
            break
        lean += 0.06
    legs, arms = {}, {}
    for tag in ("l", "r"):
        hip = root + root_turn @ (j[f"thigh_{tag}"] - j["pelvis"])
        ankle = np.asarray(feet[tag], dtype=float) + np.array([0.0, rig["ankle"], -0.03 * rig["height"]])
        thigh, shin = _reach(hip, ankle, rig["thigh"], rig["shin"], 1.0)
        legs[tag] = (thigh, shin, 0.0)
        shoulder = waist + chest @ (j[f"arm_{tag}"] - j["chest"])
        hand = np.asarray(grips[tag], dtype=float)
        upper, fore = _reach(shoulder, hand, rig["upper"], rig["fore"] + 0.03 * rig["height"], -1.0)
        arms[tag] = (upper, fore, 0.0)
    matrices, _ = _figure(rig, root, root_turn, chest_turn, rot_x(-min(0.85 * lean, 0.75)), legs, arms, straddle)
    return matrices


def build_rider(vehicle: ActorModel, person: PersonSpec, passenger: Optional[PersonSpec] = None) -> ActorModel:
    """A bicycle or motorcycle with ``person`` on it (and a passenger behind), as one model.

    The vehicle's bones come first, then each person's thirteen.
    """
    people = [(build_person(person), "seat")]
    if passenger is not None and "pillion" in vehicle.anchors:
        people.append((build_person(passenger), "pillion"))
    model = merge("rider", [vehicle] + [figure for figure, _ in people], spec=vehicle.spec)
    model.rig = {"vehicle": vehicle, "people": people, "lean": float(vehicle.rig.get("lean", 0.2))}
    return model


FOOT_DOWN_DROP = 0.12      # m a stopped cyclist comes down off the saddle, to put a foot on the ground


def pose_rider(model: ActorModel, crank_angle: float = 0.0, spin: Optional[float] = None, steer: float = 0.0,
               foot_down: bool = False) -> np.ndarray:
    """Bone matrices of a rider and their machine.

    On a bicycle ``crank_angle`` turns the pedals and the legs with them, and
    ``spin`` turns the wheels (2.6 times the cranks when left out).  On a
    motorcycle ``crank_angle`` is how far the wheels have turned.  ``foot_down``:
    stopped, the left foot off its pedal and on the ground, the machine leant
    a little that way.
    """
    vehicle = model.rig["vehicle"]
    anchors = vehicle.anchors
    if "bb" in anchors:
        machine = pedal_pose(vehicle, crank_angle, spin)
        feet = pedal_positions(vehicle, crank_angle)
    else:
        machine = wheel_pose(vehicle, crank_angle if spin is None else spin, steer)
        feet = {"foot_l": anchors["foot_l"], "foot_r": anchors["foot_r"]}
    out = [machine]
    for figure, where in model.rig["people"]:
        seat = anchors[where]
        grips = {"l": anchors["grip_l"], "r": anchors["grip_r"]}
        on = {"l": feet["foot_l"], "r": feet["foot_r"]}
        lean = model.rig["lean"]
        if where != "seat":
            # A passenger holds on to the rider and keeps their feet further back.
            grips = {tag: seat + np.array([side * 0.16, 0.30, 0.32]) for tag, side in (("l", -1.0), ("r", 1.0))}
            on = {tag: point + np.array([0.0, 0.08, -0.32]) for tag, point in on.items()}
            lean = 0.5 * lean + 0.08
        # Knees go out round the tank of a motorcycle, and a little towards the pedals of a bicycle.
        wide = abs(float(on["r"][0])) - float(figure.rig["joints"]["thigh_r"][0])
        straddle = max(0.0, wide * (0.5 if "bb" in anchors else 1.0))
        if foot_down and where == "seat":
            # Off the front of the saddle, astride the frame, the left foot out on the ground.
            seat = np.asarray(seat, dtype=float) + np.array([0.0, -FOOT_DOWN_DROP, 0.13])
            on = dict(on)
            on["l"] = np.array([-0.27, 0.02, float(seat[2]) + 0.10])
            lean = 0.6 * lean
        out.append(pose_seated(figure, seat, grips, on, lean, straddle))
    matrices = np.concatenate(out)
    if foot_down:
        # Leant over onto the foot: everything turned about the line the tyres touch the ground on.
        tilt = np.eye(4)
        tilt[:3, :3] = rot_z(0.12)
        matrices = np.einsum("ij,njk->nik", tilt, matrices)
    return matrices


def random_cyclist(seed: int) -> Tuple[VehicleSpec, PersonSpec]:
    """A rider and a bicycle that fits them."""
    rng = _rng(seed, "cyclist")
    age = str(rng.choice(["child", "teen", "adult", "elder"], p=[0.10, 0.14, 0.68, 0.08]))
    person = random_person_spec(int(rng.integers(1 << 30)), age, rider=True)
    return random_vehicle_spec(int(rng.integers(1 << 30)), "bicycle", rider_height=person.height), person


def random_motorcyclist(seed: int) -> Tuple[VehicleSpec, PersonSpec, Optional[PersonSpec]]:
    """A motorcycle, its rider and, now and then, a passenger."""
    rng = _rng(seed, "motorcyclist")
    bike = random_vehicle_spec(int(rng.integers(1 << 30)), "motorcycle")
    rider = random_person_spec(int(rng.integers(1 << 30)), "adult", rider=True)
    if rng.random() < 0.9:
        rider = _helmeted(rider, rng)
    passenger = None
    if bike.opts.get("passenger"):
        passenger = _helmeted(random_person_spec(int(rng.integers(1 << 30)), "adult", rider=True), rng)
    return bike, rider, passenger


def _helmeted(person: PersonSpec, rng) -> PersonSpec:
    colour = (0.06, 0.06, 0.07) if rng.random() < 0.5 else person.accessory
    return replace(person, headwear="helmet", accessory=colour, top_style="jacket", bottom_style="trousers")


__all__ = [
    "BONES", "GAITS", "PersonSpec", "build_person", "build_rider", "cycle_rate", "gait_for", "pose_person",
    "pose_rider", "pose_seated", "random_cyclist", "random_group", "random_motorcyclist", "random_person_spec",
    "stride_length",
]

"""Animals and birds: a random one from a seed, its mesh, and every way it moves.

    spec = random_animal_spec(7, "dog")          # size, coat, markings, ears, tail...
    model = build_animal(spec)                   # an ActorModel of a dozen bones
    model.posed(pose_animal(model, "walk", 0.3)) # a third of the way through a stride
    temper = random_temperament(7, "dog")        # how wary it is, how fast it runs

Every species is one of five body plans, built from its own proportions:

  quad     dog, cat, cow, sheep, squirrel, moose, buffalo: a trunk, a neck and head,
           four legs of two pieces each, a tail of two
  reptile  alligator, iguana, bearded dragon: the same bones, low and sprawled
  frog     the same bones, sat up, with long folded back legs
  turtle   the same bones under a shell, which head and legs draw into
  bird     crow, robin, dove, songbird, duck, vulture, hawk: a body, a head, a tail,
           two wings of two pieces each and two legs

and every one of them has the same eight loops (:data:`GAITS`), so that one
controller moves them all and one renderer draws them all: ``idle`` (breathing,
looking about), ``graze`` (nose to the ground, or pecking), ``walk``, ``run``,
``alert`` (head up, still), ``hide`` (crouched; a turtle in its shell), ``fly``
(flapping) and ``glide``.  Only birds use the last two; for the rest they are
their run and their idle.

The frame is the traffic's: x right, y up, z forward, the origin on the ground
under the middle of the body.
"""

from __future__ import annotations

import math
import zlib
from functools import lru_cache
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .mesh import ActorModel, MeshBuilder, Part, about, rot_x, rot_y, rot_z

RGB = Tuple[float, float, float]

GAITS = ("idle", "graze", "walk", "run", "alert", "hide", "fly", "glide")
CYCLE_ROWS = 16                      # poses baked for each loop

#: The coat (repainted for each animal) and its markings (its second colour).
FUR, MARKING = Part.TOP, Part.BOTTOM
FIXED = Part.TRIM                    # eyes, noses, hooves, horns, beaks, feet: the model's own colour

QUAD_BONES = ("body", "head", "tail", "tail2", "fl_up", "fl_lo", "fr_up", "fr_lo", "bl_up", "bl_lo", "br_up", "br_lo",
              "fl_ft", "fr_ft", "bl_ft", "br_ft")
QUAD_PARENTS = (-1, 0, 0, 2, 0, 4, 0, 6, 0, 8, 0, 10, 5, 7, 9, 11)
BIRD_BONES = ("body", "head", "tail", "wing_l", "tip_l", "wing_r", "tip_r", "leg_l", "leg_r")
BIRD_PARENTS = (-1, 0, 0, 0, 3, 0, 5, 0, 0)

ANIMALS = ("dog", "cat", "cow", "sheep", "squirrel", "moose", "buffalo", "turtle", "alligator", "iguana",
           "bearded_dragon", "frog")
BIRDS = ("crow", "robin", "dove", "songbird", "duck", "vulture", "hawk")
SPECIES = ANIMALS + BIRDS

BLACK = (0.04, 0.04, 0.045)
EYE = (0.03, 0.025, 0.02)
HOOF = (0.10, 0.08, 0.07)
NOSE = (0.12, 0.08, 0.08)
PINK = (0.78, 0.52, 0.50)
HORN = (0.78, 0.74, 0.62)


@dataclass(frozen=True)
class Kind:
    """A species: its body plan, its size and look, and how it gets about.

    ``dims`` are its proportions at size 1 [m] (see each builder for what it reads),
    ``size`` the range its size is drawn from.  ``coats`` and ``marks`` are the
    colours its coat and markings are drawn from, ``patterns`` how the markings lie
    (with their chances).  The rest is its temperament (see :class:`Temperament`).
    """

    family: str
    dims: Dict[str, float]
    size: Tuple[float, float]
    coats: Tuple[RGB, ...]
    marks: Tuple[RGB, ...]
    patterns: Dict[str, float]
    features: Dict[str, float] = field(default_factory=dict)      # optional parts, with their chances
    trim: Dict[str, RGB] = field(default_factory=dict)             # fixed colours: eye, nose, hoof, beak, feet, head...
    mass_kg: float = 10.0
    walk: float = 1.0               # m/s
    run: float = 5.0
    notice: float = 25.0            # m: how near a car must come before it looks up
    flee: float = 12.0              # m: ...and before it runs
    reaction: Tuple[float, float] = (0.3, 1.0)
    freeze: float = 0.1             # chance it stands frozen instead of running
    toward: float = 0.1             # chance it runs any way at all, the car's included
    calm: float = 0.0               # chance it does not mind cars at all
    roams: float = 0.15             # chance a wander takes it over the road
    zigzag: float = 0.0             # how often it changes its mind while running [1/s]
    fly: float = 0.0                # m/s in the air (birds)
    takeoff: Tuple[float, float] = (0.2, 0.6)   # s from deciding to go to leaving the ground
    stubborn: float = 0.0           # chance a bird walks out of the way instead of flying
    flap_hz: float = 6.0            # wing beats a second
    glides: float = 0.0             # share of the time in the air it glides
    hops: bool = False              # small birds hop with both feet
    perches: float = 0.0            # share found up on wires, poles, signs and roofs
    road: float = 0.0               # share of birds on the ground found in the road itself


KINDS: Dict[str, Kind] = {
    "dog": Kind(
        "quad", dict(trunk=0.62, th=0.16, tw=0.13, leg=0.32, lt=0.036, neck=0.17, neck_up=42.0, head=0.24, hh=0.13,
                     snout=0.45, muzzle=0.55, head_down=12.0, tail=0.34, tail_t=0.028, tail_up=25.0, tail_bend=10.0,
                     chest=1.12, tuck=0.75),
        (0.55, 1.3), ((0.06, 0.05, 0.05), (0.35, 0.22, 0.12), (0.62, 0.45, 0.25), (0.80, 0.62, 0.34), (0.90, 0.88, 0.84),
                      (0.45, 0.45, 0.47), (0.55, 0.28, 0.12), (0.20, 0.14, 0.10)),
        ((0.92, 0.90, 0.86), (0.08, 0.07, 0.06), (0.62, 0.45, 0.25), (0.80, 0.70, 0.55)),
        {"solid": 0.3, "belly": 0.25, "patches": 0.2, "saddle": 0.12, "socks": 0.13},
        {"floppy": 0.5},
        {"eye": EYE, "nose": BLACK, "paw": (0.12, 0.10, 0.09)}, 25.0,
        walk=1.3, run=9.0, notice=35.0, flee=8.0, reaction=(0.2, 0.7), freeze=0.05, toward=0.3, calm=0.15, roams=0.3,
        zigzag=0.4),
    "cat": Kind(
        "quad", dict(trunk=0.40, th=0.085, tw=0.07, leg=0.16, lt=0.021, neck=0.06, neck_up=40.0, head=0.10, hh=0.085,
                     snout=0.15, muzzle=0.7, head_down=0.0, tail=0.30, tail_t=0.017, tail_up=20.0, tail_bend=-60.0,
                     chest=1.0, tuck=0.85),
        (0.8, 1.15), ((0.05, 0.05, 0.05), (0.42, 0.42, 0.44), (0.82, 0.48, 0.18), (0.92, 0.90, 0.86), (0.50, 0.38, 0.26),
                      (0.88, 0.78, 0.60)),
        ((0.94, 0.93, 0.90), (0.15, 0.12, 0.10), (0.85, 0.50, 0.20), (0.30, 0.26, 0.24)),
        {"solid": 0.3, "tabby": 0.3, "belly": 0.15, "patches": 0.15, "socks": 0.1},
        {"pointy": 1.0}, {"eye": (0.45, 0.55, 0.15), "nose": PINK, "paw": PINK}, 4.5,
        walk=0.8, run=8.0, notice=25.0, flee=10.0, reaction=(0.1, 0.4), freeze=0.15, toward=0.15, roams=0.2, zigzag=0.3),
    "cow": Kind(
        "quad", dict(trunk=1.70, th=0.42, tw=0.33, leg=0.72, lt=0.085, neck=0.40, neck_up=12.0, head=0.58, hh=0.31,
                     snout=0.35, muzzle=0.72, head_down=40.0, tail=0.85, tail_t=0.035, tail_up=-78.0, tail_bend=0.0,
                     chest=1.05, tuck=0.95),
        (0.85, 1.1), ((0.06, 0.05, 0.05), (0.38, 0.20, 0.12), (0.62, 0.30, 0.14), (0.92, 0.90, 0.85), (0.85, 0.75, 0.55)),
        ((0.94, 0.93, 0.90), (0.06, 0.05, 0.05), (0.40, 0.22, 0.12)),
        {"patches": 0.4, "solid": 0.3, "face": 0.2, "belly": 0.1},
        {"horns": 0.4, "small_ears": 1.0, "tuft": 1.0},
        {"eye": EYE, "nose": (0.70, 0.52, 0.50), "hoof": HOOF, "horn": HORN, "tuft": (0.10, 0.08, 0.07)}, 650.0,
        walk=1.0, run=4.0, notice=30.0, flee=5.0, reaction=(0.8, 2.5), freeze=0.4, toward=0.05, calm=0.6, roams=0.2),
    "sheep": Kind(
        "quad", dict(trunk=0.95, th=0.30, tw=0.27, leg=0.38, lt=0.032, neck=0.20, neck_up=28.0, head=0.35, hh=0.20,
                     snout=0.4, muzzle=0.6, head_down=35.0, tail=0.14, tail_t=0.04, tail_up=-70.0, tail_bend=0.0,
                     chest=1.0, tuck=0.95),
        (0.85, 1.1), ((0.92, 0.90, 0.82), (0.86, 0.82, 0.72), (0.75, 0.72, 0.66), (0.40, 0.33, 0.26), (0.12, 0.10, 0.09)),
        ((0.08, 0.07, 0.06), (0.88, 0.85, 0.78), (0.35, 0.28, 0.22)),
        {"face": 0.75, "solid": 0.25},
        {"wool": 1.0, "small_ears": 1.0}, {"eye": EYE, "nose": NOSE, "hoof": HOOF}, 70.0,
        walk=0.9, run=5.0, notice=40.0, flee=15.0, reaction=(0.4, 1.2), freeze=0.2, toward=0.15, calm=0.2, roams=0.15,
        zigzag=0.2),
    "squirrel": Kind(
        "quad", dict(trunk=0.19, th=0.045, tw=0.038, leg=0.055, lt=0.011, neck=0.03, neck_up=45.0, head=0.06, hh=0.036,
                     snout=0.3, muzzle=0.55, head_down=0.0, tail=0.21, tail_t=0.026, tail_up=70.0, tail_bend=-60.0,
                     chest=1.0, tuck=0.85),
        (0.85, 1.15), ((0.45, 0.43, 0.42), (0.55, 0.30, 0.15), (0.10, 0.09, 0.09), (0.50, 0.40, 0.30)),
        ((0.92, 0.90, 0.85), (0.80, 0.68, 0.50)),
        {"belly": 0.85, "solid": 0.15},
        {"pointy": 1.0, "bushy": 1.0}, {"eye": EYE, "nose": NOSE, "paw": (0.20, 0.16, 0.13)}, 0.5,
        walk=0.6, run=5.0, notice=15.0, flee=8.0, reaction=(0.1, 0.5), freeze=0.3, toward=0.35, roams=0.5, zigzag=2.5),
    "moose": Kind(
        "quad", dict(trunk=1.95, th=0.48, tw=0.36, leg=1.05, lt=0.075, neck=0.50, neck_up=22.0, head=0.66, hh=0.26,
                     snout=0.55, muzzle=0.9, head_down=48.0, tail=0.12, tail_t=0.04, tail_up=-60.0, tail_bend=0.0,
                     chest=1.12, tuck=0.9, hump=0.25),
        (0.85, 1.1), ((0.20, 0.14, 0.10), (0.28, 0.20, 0.14), (0.14, 0.11, 0.09)),
        ((0.60, 0.55, 0.48), (0.48, 0.40, 0.32)),
        {"socks": 1.0},
        {"antlers": 0.5, "big_ears": 1.0, "bell": 1.0}, {"eye": EYE, "nose": (0.10, 0.07, 0.06), "hoof": HOOF,
                                                         "horn": (0.62, 0.55, 0.44)}, 450.0,
        walk=1.3, run=8.0, notice=45.0, flee=12.0, reaction=(0.8, 2.5), freeze=0.45, toward=0.25, calm=0.25, roams=0.55,
        zigzag=0.3),
    "buffalo": Kind(
        "quad", dict(trunk=2.20, th=0.55, tw=0.42, leg=0.68, lt=0.10, neck=0.22, neck_up=-5.0, head=0.68, hh=0.52,
                     snout=0.3, muzzle=0.8, head_down=62.0, tail=0.55, tail_t=0.03, tail_up=-75.0, tail_bend=0.0,
                     chest=1.25, tuck=0.85, hump=0.55),
        (0.88, 1.1), ((0.30, 0.20, 0.12), (0.36, 0.25, 0.15), (0.24, 0.17, 0.11)),
        ((0.15, 0.10, 0.07), (0.20, 0.13, 0.09)),
        {"front": 1.0},
        {"horns": 1.0, "beard": 1.0, "small_ears": 1.0, "tuft": 1.0},
        {"eye": EYE, "nose": (0.08, 0.06, 0.05), "hoof": HOOF, "horn": (0.12, 0.10, 0.09), "tuft": (0.10, 0.07, 0.05)},
        800.0, walk=1.0, run=7.0, notice=30.0, flee=6.0, reaction=(1.0, 3.0), freeze=0.35, toward=0.2, calm=0.65,
        roams=0.3),
    "turtle": Kind(
        "turtle", dict(shell=0.26, sh=0.10, sw=0.20, leg=0.018, head=0.07, neck=0.05, tail=0.05),
        (0.55, 1.6), ((0.30, 0.32, 0.18), (0.26, 0.22, 0.14), (0.20, 0.24, 0.16), (0.36, 0.30, 0.18)),
        ((0.42, 0.40, 0.20), (0.15, 0.13, 0.10), (0.45, 0.34, 0.16)),
        {"scutes": 0.7, "solid": 0.3},
        {}, {"eye": EYE, "skin": (0.30, 0.32, 0.22), "belly": (0.72, 0.62, 0.38)}, 3.0,
        walk=0.07, run=0.15, notice=12.0, flee=5.0, reaction=(0.3, 1.5), freeze=0.9, toward=0.0, calm=0.2, roams=0.8),
    "alligator": Kind(
        "reptile", dict(length=3.0, trunk=0.36, th=0.07, tw=0.11, clear=0.035, head=0.17, snout=0.62, tail=0.46,
                        ul=0.09, lt=0.03, flat=0.55),
        (0.6, 1.25), ((0.14, 0.15, 0.10), (0.20, 0.21, 0.14), (0.10, 0.10, 0.08)),
        ((0.75, 0.70, 0.52), (0.62, 0.58, 0.42)),
        {"belly": 1.0},
        {"scales": 1.0}, {"eye": (0.55, 0.50, 0.15), "teeth": (0.85, 0.82, 0.72)}, 250.0,
        walk=0.35, run=3.5, notice=15.0, flee=4.0, reaction=(0.5, 2.0), freeze=0.5, toward=0.25, calm=0.55, roams=0.35),
    "iguana": Kind(
        "reptile", dict(length=1.25, trunk=0.26, th=0.06, tw=0.065, clear=0.05, head=0.085, snout=0.3, tail=0.64,
                        ul=0.07, lt=0.016, flat=0.85),
        (0.7, 1.3), ((0.30, 0.48, 0.20), (0.45, 0.50, 0.36), (0.55, 0.40, 0.22), (0.38, 0.40, 0.36)),
        ((0.20, 0.22, 0.16), (0.70, 0.55, 0.30), (0.12, 0.30, 0.12)),
        {"bands": 0.8, "solid": 0.2},
        {"crest": 1.0, "dewlap": 1.0}, {"eye": (0.60, 0.40, 0.10)}, 4.0,
        walk=0.3, run=4.0, notice=12.0, flee=6.0, reaction=(0.2, 0.8), freeze=0.3, toward=0.2, roams=0.4, zigzag=0.6),
    "bearded_dragon": Kind(
        "reptile", dict(length=0.45, trunk=0.40, th=0.075, tw=0.115, clear=0.045, head=0.17, snout=0.25, tail=0.42,
                        ul=0.075, lt=0.028, flat=0.55),
        (0.75, 1.2), ((0.72, 0.58, 0.36), (0.80, 0.55, 0.25), (0.62, 0.52, 0.40), (0.85, 0.72, 0.38)),
        ((0.45, 0.32, 0.20), (0.92, 0.80, 0.55)),
        {"bands": 0.6, "belly": 0.4},
        {"beard": 1.0, "spikes": 1.0}, {"eye": EYE}, 0.5,
        walk=0.2, run=2.5, notice=8.0, flee=4.0, reaction=(0.3, 1.2), freeze=0.6, toward=0.2, calm=0.3, roams=0.4),
    "frog": Kind(
        "frog", dict(body=0.09, bh=0.045, bw=0.06),
        (0.7, 1.6), ((0.25, 0.48, 0.18), (0.40, 0.38, 0.22), (0.30, 0.36, 0.20), (0.50, 0.55, 0.25)),
        ((0.12, 0.18, 0.08), (0.85, 0.82, 0.62)),
        {"spots": 0.7, "belly": 0.3},
        {}, {"eye": (0.60, 0.50, 0.10)}, 0.08,
        walk=0.25, run=1.6, notice=8.0, flee=4.0, reaction=(0.1, 0.8), freeze=0.4, toward=0.3, roams=0.8, zigzag=1.0),
    # Birds: ``body`` long, ``bh`` high, ``bw`` wide; ``span`` wing tip to tip; ``leg`` to the body.
    "crow": Kind(
        "bird", dict(body=0.30, bh=0.11, bw=0.10, head=0.042, neck=0.02, beak=0.055, tail=0.17, span=0.95, leg=0.08,
                     chord=0.18, posture=18.0, beak_r=0.013),
        (0.85, 1.15), ((0.05, 0.05, 0.06), (0.07, 0.07, 0.09)), ((0.10, 0.10, 0.12),), {"solid": 1.0},
        {}, {"eye": EYE, "beak": BLACK, "feet": BLACK, "head": (0.05, 0.05, 0.06)}, 0.45,
        walk=0.5, run=1.5, notice=30.0, flee=10.0, reaction=(0.2, 0.6), fly=11.0, takeoff=(0.25, 0.6), stubborn=0.1,
        flap_hz=3.2, glides=0.2, perches=0.45, road=0.6),
    "robin": Kind(
        "bird", dict(body=0.15, bh=0.075, bw=0.065, head=0.03, neck=0.008, beak=0.02, tail=0.10, span=0.36, leg=0.05,
                     chord=0.075, posture=28.0, beak_r=0.006),
        (0.9, 1.1), ((0.32, 0.30, 0.28), (0.36, 0.32, 0.28)), ((0.82, 0.38, 0.14), (0.74, 0.34, 0.15)), {"breast": 1.0},
        {}, {"eye": EYE, "beak": (0.85, 0.65, 0.15), "feet": (0.40, 0.30, 0.22), "head": (0.12, 0.11, 0.10)}, 0.08,
        walk=0.6, run=1.8, notice=18.0, flee=8.0, reaction=(0.1, 0.4), fly=9.0, takeoff=(0.05, 0.2), stubborn=0.0,
        flap_hz=12.0, glides=0.05, hops=True, perches=0.55, road=0.3),
    "dove": Kind(
        "bird", dict(body=0.20, bh=0.085, bw=0.08, head=0.026, neck=0.012, beak=0.016, tail=0.14, span=0.48, leg=0.04,
                     chord=0.09, posture=10.0, beak_r=0.005),
        (0.85, 1.15), ((0.62, 0.55, 0.48), (0.50, 0.52, 0.56), (0.42, 0.42, 0.48), (0.75, 0.74, 0.72)),
        ((0.75, 0.66, 0.58), (0.55, 0.50, 0.55)), {"belly": 0.7, "solid": 0.3},
        {}, {"eye": EYE, "beak": (0.15, 0.12, 0.12), "feet": (0.80, 0.42, 0.42), "head": (0.55, 0.50, 0.48)}, 0.15,
        walk=0.5, run=1.4, notice=20.0, flee=7.0, reaction=(0.2, 0.6), fly=12.0, takeoff=(0.2, 0.5), stubborn=0.15,
        flap_hz=6.0, glides=0.15, perches=0.6, road=0.5),
    "songbird": Kind(
        "bird", dict(body=0.10, bh=0.05, bw=0.045, head=0.022, neck=0.005, beak=0.012, tail=0.06, span=0.23, leg=0.03,
                     chord=0.05, posture=22.0, beak_r=0.006),
        (0.85, 1.15), ((0.45, 0.33, 0.22), (0.88, 0.75, 0.12), (0.75, 0.10, 0.08), (0.20, 0.38, 0.70),
                       (0.35, 0.36, 0.32)),
        ((0.85, 0.80, 0.70), (0.95, 0.90, 0.80), (0.60, 0.55, 0.45)), {"belly": 0.8, "solid": 0.2},
        {}, {"eye": EYE, "beak": (0.30, 0.25, 0.20), "feet": (0.35, 0.28, 0.22)}, 0.025,
        walk=0.4, run=1.2, notice=15.0, flee=9.0, reaction=(0.05, 0.25), fly=8.0, takeoff=(0.03, 0.12),
        flap_hz=16.0, glides=0.0, hops=True, perches=0.75, road=0.25),
    "duck": Kind(
        "bird", dict(body=0.38, bh=0.14, bw=0.17, head=0.045, neck=0.10, beak=0.055, tail=0.08, span=0.85, leg=0.05,
                     chord=0.16, posture=-2.0, beak_r=0.016),
        (0.85, 1.15), ((0.42, 0.32, 0.22), (0.55, 0.52, 0.48), (0.48, 0.36, 0.24)),
        ((0.60, 0.48, 0.34), (0.80, 0.78, 0.74)), {"belly": 1.0},
        {"bill": 1.0}, {"eye": EYE, "beak": (0.90, 0.70, 0.15), "feet": (0.95, 0.50, 0.10),
                        "head": (0.10, 0.35, 0.18)}, 1.1,
        walk=0.4, run=1.0, notice=20.0, flee=6.0, reaction=(0.3, 0.9), fly=14.0, takeoff=(0.4, 0.9), stubborn=0.4,
        flap_hz=5.0, glides=0.05, perches=0.0, road=0.5),
    "vulture": Kind(
        "bird", dict(body=0.60, bh=0.26, bw=0.25, head=0.05, neck=0.11, beak=0.055, tail=0.24, span=1.75, leg=0.13,
                     chord=0.38, posture=30.0, beak_r=0.016),
        (0.92, 1.12), ((0.10, 0.08, 0.07), (0.14, 0.11, 0.09)), ((0.20, 0.17, 0.15), (0.45, 0.42, 0.40)),
        {"solid": 0.6, "belly": 0.4},
        {"bald": 1.0, "hooked": 1.0}, {"eye": EYE, "beak": (0.85, 0.80, 0.72), "feet": (0.60, 0.58, 0.55),
                                        "head": (0.62, 0.22, 0.18)}, 2.0,
        walk=0.5, run=1.6, notice=20.0, flee=5.0, reaction=(0.6, 1.8), fly=10.0, takeoff=(0.9, 1.8), stubborn=0.35,
        flap_hz=1.3, glides=0.8, perches=0.3, road=0.85),
    "hawk": Kind(
        "bird", dict(body=0.40, bh=0.15, bw=0.14, head=0.045, neck=0.02, beak=0.035, tail=0.20, span=1.2, leg=0.10,
                     chord=0.26, posture=38.0, beak_r=0.012),
        (0.85, 1.15), ((0.36, 0.24, 0.15), (0.30, 0.22, 0.16), (0.45, 0.32, 0.20)),
        ((0.90, 0.86, 0.78), (0.82, 0.74, 0.62)), {"belly": 1.0},
        {"hooked": 1.0}, {"eye": (0.70, 0.50, 0.10), "beak": (0.18, 0.16, 0.16), "feet": (0.88, 0.75, 0.20),
                          "tail": (0.65, 0.30, 0.15)}, 1.1,
        walk=0.4, run=1.2, notice=40.0, flee=8.0, reaction=(0.3, 0.9), fly=13.0, takeoff=(0.4, 0.9), stubborn=0.1,
        flap_hz=2.4, glides=0.6, perches=0.85, road=0.4),
}


@dataclass(frozen=True)
class AnimalSpec:
    """One animal's body: what it is, how big, its coat and how it is marked."""

    seed: int
    species: str
    family: str
    size: float
    coat: RGB
    marking: RGB
    pattern: str
    features: Tuple[str, ...]
    length: float = 0.0             # nose to tail, or beak to tail [m]
    height: float = 0.0             # standing [m]
    width: float = 0.0
    mass_kg: float = 1.0

    @property
    def kind(self) -> Kind:
        return KINDS[self.species]

    def dim(self, name: str, default: float = 0.0) -> float:
        """A proportion of its kind at its size [m]; angles and shares as they are.

        A reptile's proportions are shares of its whole ``length``."""
        value = self.kind.dims.get(name, default)
        if name in _UNSCALED:
            return value
        if self.family == "reptile" and name != "length":
            return value * self.dim("length")
        return value * self.size


_UNSCALED = {"neck_up", "head_down", "tail_up", "tail_bend", "snout", "muzzle", "chest", "tuck", "hump", "flat", "posture"}


@dataclass(frozen=True)
class Temperament:
    """How one animal gets on: how soon it notices a car, what it does then, and how fast.

    ``notice`` and ``flee`` are distances [m] (stretched by the car's speed in use);
    ``reaction`` how long it takes to act [s]; ``freeze`` the chance it stands frozen,
    ``toward`` the chance it bolts any way at all (into the road, at the car), ``calm``
    that it pays cars no mind until they are on it.  Birds: ``takeoff`` [s] from deciding
    to leaving the ground, ``stubborn`` that it walks aside instead.
    """

    walk: float
    run: float
    notice: float
    flee: float
    reaction: float
    freeze: float
    toward: float
    calm: bool
    roams: float
    zigzag: float
    fly: float
    takeoff: float
    stubborn: bool
    glides: float
    patience: float                 # s it puts up with a car standing over it before moving off


def _rng(seed: int, tag: str) -> np.random.Generator:
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, zlib.crc32(tag.encode())])


def _shade(rng, colour: Sequence[float], spread: float = 0.12) -> RGB:
    gain = float(rng.uniform(1.0 - spread, 1.0 + 0.6 * spread))
    return tuple(float(np.clip(c * gain + t, 0.02, 0.97)) for c, t in zip(colour, rng.normal(0.0, 0.015, 3)))


def _pick(rng, table: Dict[str, float]) -> str:
    names = list(table)
    p = np.array([table[n] for n in names], dtype=float)
    return str(names[int(rng.choice(len(names), p=p / p.sum()))])


def random_animal_spec(seed: int, species: Optional[str] = None) -> AnimalSpec:
    """The animal of ``seed`` (of ``species``, or any)."""
    rng = _rng(seed, "animal")
    if species is None:
        species = str(SPECIES[int(rng.integers(len(SPECIES)))])
    kind = KINDS[species]
    size = float(rng.uniform(*kind.size))
    coat = _shade(rng, kind.coats[int(rng.integers(len(kind.coats)))])
    marking = _shade(rng, kind.marks[int(rng.integers(len(kind.marks)))])
    pattern = _pick(rng, kind.patterns)
    features = tuple(name for name, chance in kind.features.items() if rng.random() < chance)
    if species == "dog" and "floppy" not in features:
        features += ("pointy",)
    if species == "duck" and rng.random() < 0.5:
        features += ("drake",)                  # the green head; a hen is brown all over
    spec = AnimalSpec(seed, species, kind.family, size, coat, marking, pattern, features,
                      mass_kg=float(kind.mass_kg * size ** 3))
    model = build_animal(spec)
    w, h, length = model.size
    return AnimalSpec(seed, species, kind.family, size, coat, marking, pattern, features, length, h, w, spec.mass_kg)


def random_temperament(seed: int, species: str) -> Temperament:
    """How the animal of ``seed`` behaves: its kind's ways, give or take."""
    rng = _rng(seed, "temper")
    k = KINDS[species]
    spread = lambda lo=0.75, hi=1.3: float(rng.uniform(lo, hi))
    return Temperament(
        walk=k.walk * spread(0.8, 1.2), run=k.run * spread(0.8, 1.15), notice=k.notice * spread(0.6, 1.5),
        flee=k.flee * spread(0.6, 1.5), reaction=float(rng.uniform(*k.reaction)),
        freeze=float(np.clip(k.freeze * spread(0.5, 1.5), 0.0, 0.95)), toward=float(np.clip(k.toward * spread(0.5, 1.6), 0.0, 0.6)),
        calm=bool(rng.random() < k.calm), roams=float(np.clip(k.roams * spread(0.5, 1.6), 0.0, 1.0)),
        zigzag=k.zigzag * spread(), fly=k.fly * spread(0.85, 1.15), takeoff=float(rng.uniform(*k.takeoff)),
        stubborn=bool(rng.random() < k.stubborn), glides=k.glides, patience=float(rng.uniform(2.0, 9.0)),
    )


# -- building ---------------------------------------------------------------------------------

def _ring(z: float, yc: float, rx: float, ry: float, n: int = 10, x0: float = 0.0, top: float = 1.0) -> List[np.ndarray]:
    """An ellipse across the body at ``z`` (``top`` squeezes its upper half)."""
    out = []
    for i in range(n):
        a = 2.0 * math.pi * (i + 0.5) / n
        c = math.cos(a)
        out.append(np.array([x0 + rx * math.sin(a), yc + ry * c * (top if c > 0.0 else 1.0), z]))
    return out


def _cone(mb: MeshBuilder, base, tip, r: float, sides: int = 5) -> None:
    mb.frustum(base, tip, r, r * 0.04, sides)


def _eyes(mb: MeshBuilder, centre, forward, side: float, up: float, r: float, colour) -> None:
    """Two eyes either side of ``centre``: ``side`` out, ``up`` up, ``forward`` along."""
    mb.use(FIXED, colour)
    for s in (-1.0, 1.0):
        c = np.asarray(centre, dtype=float) + np.array([s * side, up, forward])
        mb.ellipsoid(c, (r, r, r), slices=5, stacks=3)


def _blob(mb: MeshBuilder, p0, p1, r: float, rings: int = 6, sides: int = 7) -> None:
    """A fat spindle from ``p0`` to ``p1``, ``r`` round at its middle: a bushy tail."""
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    if length < 1e-9:
        return
    axis /= length
    u = np.array([1.0, 0.0, 0.0])
    u = u - np.dot(u, axis) * axis
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    out = []
    for t in np.linspace(0.04, 0.96, rings):
        radius = r * math.sin(math.pi * t) ** 0.6
        c = p0 + axis * length * t
        out.append([c + radius * (math.cos(a) * u + math.sin(a) * v)
                    for a in (2.0 * math.pi * (i + 0.5) / sides for i in range(sides))])
    mb.loft(out)


class _Rig:
    """Bones as they are made: name, parent, joint."""

    def __init__(self, names: Sequence[str], parents: Sequence[int]) -> None:
        self.names, self.parents = tuple(names), tuple(parents)
        self.joints = {name: np.zeros(3) for name in names}

    def at(self, name: str, joint) -> int:
        self.joints[name] = np.asarray(joint, dtype=float)
        return self.names.index(name)

    def bone(self, name: str) -> int:
        return self.names.index(name)


def _limb(mb: MeshBuilder, rig: _Rig, prefix: str, points, radii, coat, end_colour, end: str) -> None:
    """A leg in three: thigh (or upper arm), shin (or forearm), and the long foot (or the cannon of a
    hoofed animal), each on its own bone; then a paw or a hoof."""
    hip, knee, ankle, foot = (np.asarray(p, dtype=float) for p in points)
    r = radii
    mb.use(FUR, coat, rig.at(prefix + "_up", hip))
    mb.frustum(hip, knee, r[0], r[1], 7)
    mb.ellipsoid(knee, (r[1], r[1], r[1]), slices=6, stacks=3)
    mb.use(FUR, coat, rig.at(prefix + "_lo", knee))
    mb.frustum(knee, ankle, r[1] * 0.95, r[2], 6)
    mb.ellipsoid(ankle, (r[2] * 1.05, r[2] * 1.05, r[2] * 1.1), slices=6, stacks=3)
    mb.use(FUR, coat, rig.at(prefix + "_ft", ankle))
    mb.frustum(ankle, foot + np.array([0.0, 0.6 * r[3], 0.0]), r[2] * 0.9, r[3], 6)
    if end == "hoof":
        mb.use(FIXED, end_colour)
        mb.frustum(foot + np.array([0.0, 1.5 * r[3], 0.0]), foot + np.array([0.0, 0.0, 0.25 * r[3]]), r[3] * 1.05,
                   r[3] * 1.3, 6)
    else:
        # A compact paw: round, a little longer than wide, toes forward.
        mb.use(FUR, end_colour)
        mb.ellipsoid(foot + np.array([0.0, 0.55 * r[3], 0.7 * r[3]]), (1.25 * r[3], 0.62 * r[3], 1.45 * r[3]),
                     slices=7, stacks=3)


def _quad(spec: AnimalSpec) -> ActorModel:
    k, d = spec.kind, spec.dim
    rng = _rng(spec.seed, "quad-shape")
    L, th, tw, leg, lt = d("trunk"), d("th"), d("tw"), d("leg"), d("lt")
    chest, tuck, hump = d("chest", 1.0), d("tuck", 0.9), d("hump", 0.0)
    feat = set(spec.features)
    yb = leg + th * 0.9
    coat, mark = spec.coat, spec.marking
    rig = _Rig(QUAD_BONES, QUAD_PARENTS)
    mb = MeshBuilder()
    mb.use(FUR, (1.0, 1.0, 1.0), rig.at("body", (0.0, yb, 0.0)))
    # The trunk: from the rump to the chest, deeper at the chest, tucked at the belly, a hump over the shoulders.
    rings = []
    shape = ((-0.50, 0.10, 0.40, 0.45), (-0.44, 0.03, 0.82, 0.80), (-0.30, 0.0, 0.95, 0.97), (-0.10, 0.0, tuck, 0.98),
             (0.12, 0.0, 0.5 * (1.0 + chest), 1.0), (0.30, -0.02, chest, 0.97), (0.42, 0.06, 0.9 * chest, 0.86),
             (0.50, 0.16, 0.55, 0.55))
    for zf, dy, sy, sx in shape:
        bump = max(0.0, 1.0 - abs(zf - 0.30) / 0.28) if hump else 0.0
        # (A belly tucked up keeps the back level: only the underside comes up.)
        drop = (1.0 - sy) * th * 0.5
        rings.append(_ring(zf * L, yb + dy * th + drop + hump * th * 0.55 * bump, sx * tw,
                           (sy + hump * 0.55 * bump) * th, 12, top=1.0))
    mb.loft(rings)
    if "wool" in feat:
        # Fleece: lumps over the back and sides.
        for _ in range(18):
            a = rng.uniform(-1.1, 1.1)
            zf = rng.uniform(-0.42, 0.38)
            c = np.array([tw * 0.95 * math.sin(a), yb + th * 0.9 * math.cos(a), zf * L])
            mb.ellipsoid(c, (0.38 * tw, 0.30 * th, 0.18 * L), slices=6, stacks=3)
    # Neck and head, on one bone from the shoulders.
    neck0 = np.array([0.0, yb + 0.25 * th + hump * 0.4 * th, 0.40 * L])
    na = math.radians(d("neck_up"))
    neck_dir = np.array([0.0, math.sin(na), math.cos(na)])
    head0 = neck0 + neck_dir * d("neck")
    hb = rig.at("head", neck0)
    mb.use(FUR, (1.0, 1.0, 1.0), hb)
    hl, hh = d("head"), d("hh")
    # (The neck meets the head no wider than the head: a thick neck made a head look tiny.)
    mb.frustum(neck0 - neck_dir * 0.1 * th, head0, 0.62 * th,
               min(0.42 * th * (1.3 if spec.species == "buffalo" else 1.0), 0.6 * hh), 8)
    ha = math.radians(d("head_down"))
    hd = np.array([0.0, -math.sin(ha), math.cos(ha)])
    up = np.array([0.0, math.cos(ha), math.sin(ha)])
    skull = head0 + hd * 0.28 * hl + up * 0.08 * hh
    mb.ellipsoid(skull, (0.46 * hh, 0.5 * hh, 0.42 * hl), slices=8, stacks=4, lowest=-0.9)
    sf, muzzle = d("snout"), d("muzzle")
    tip = head0 + hd * hl
    mb.frustum(skull + hd * 0.1 * hl, tip, 0.40 * hh, 0.40 * hh * muzzle, 7)
    mb.use(FIXED, k.trim.get("nose", NOSE))
    mb.ellipsoid(tip + hd * 0.01 * hl, (0.24 * hh * muzzle + 0.02 * hh, 0.18 * hh, 0.05 * hl + 0.004), slices=6, stacks=3)
    _eyes(mb, skull + hd * 0.18 * hl, 0.0, 0.36 * hh, 0.18 * hh, max(0.06 * hh, 0.004), k.trim.get("eye", EYE))
    ear_base = skull + up * 0.40 * hh - hd * 0.05 * hl
    mb.use(FUR, (1.0, 1.0, 1.0), hb)
    for s in (-1.0, 1.0):
        root = ear_base + np.array([s * 0.30 * hh, 0.0, 0.0])
        if "pointy" in feat:
            mb.frustum(root, root + np.array([s * 0.12 * hh, 0.55 * hh, -0.05 * hh]), 0.16 * hh, 0.01 * hh, 4,
                       squash=0.45, side=(0.0, 0.0, 1.0))
        elif "floppy" in feat:
            mb.frustum(root, root + np.array([s * 0.38 * hh, -0.65 * hh, -0.05 * hh]), 0.18 * hh, 0.12 * hh, 5,
                       squash=0.3, side=(0.0, 0.0, 1.0))
        elif "big_ears" in feat:
            mb.frustum(root, root + np.array([s * 0.65 * hh, 0.30 * hh, -0.1 * hh]), 0.14 * hh, 0.05 * hh, 5,
                       squash=0.35, side=(0.0, 1.0, 0.0))
        else:
            mb.frustum(root, root + np.array([s * 0.45 * hh, 0.0, -0.05 * hh]), 0.12 * hh, 0.07 * hh, 5,
                       squash=0.4, side=(0.0, 1.0, 0.0))
    if "horns" in feat:
        mb.use(FIXED, k.trim.get("horn", HORN))
        for s in (-1.0, 1.0):
            root = ear_base + np.array([s * 0.30 * hh, 0.05 * hh, 0.05 * hl])
            bend = root + np.array([s * 0.45 * hh, 0.12 * hh, 0.0])
            if spec.species == "buffalo":
                mb.frustum(root, bend, 0.09 * hh, 0.06 * hh, 5)
                mb.frustum(bend, bend + np.array([0.0, 0.32 * hh, 0.05 * hh]), 0.06 * hh, 0.01 * hh, 5)
            else:
                mb.frustum(root, bend, 0.07 * hh, 0.05 * hh, 5)
                mb.frustum(bend, bend + np.array([s * 0.12 * hh, 0.40 * hh, 0.15 * hh]), 0.05 * hh, 0.01 * hh, 5)
    if "antlers" in feat:
        mb.use(FIXED, k.trim.get("horn", HORN))
        for s in (-1.0, 1.0):
            root = ear_base + np.array([s * 0.22 * hh, 0.08 * hh, 0.08 * hl])
            out = root + np.array([s * 0.55 * hh, 0.30 * hh, 0.0])
            mb.frustum(root, out, 0.07 * hh, 0.06 * hh, 5)
            # The palm: a broad flat blade, with tines along its edge.
            palm = out + np.array([s * 0.9 * hh, 0.35 * hh, -0.05 * hh])
            mb.frustum(out, palm, 0.35 * hh, 0.30 * hh, 6, squash=0.12, side=(0.0, 0.0, 1.0))
            for t in range(4):
                base = out + (palm - out) * (0.35 + 0.2 * t) + np.array([0.0, 0.28 * hh, 0.0])
                _cone(mb, base, base + np.array([s * 0.1 * hh, 0.35 * hh, 0.04 * hh]), 0.05 * hh, 4)
    if "bell" in feat:
        mb.use(FUR, (1.0, 1.0, 1.0), hb)
        throat = head0 + hd * 0.15 * hl - up * 0.5 * hh
        mb.frustum(throat, throat - up * 0.55 * hh, 0.08 * hh, 0.04 * hh, 5, squash=0.4, side=(0.0, 0.0, 1.0))
    if "beard" in feat:
        mb.use(MARKING, (1.0, 1.0, 1.0), hb)
        chin = head0 + hd * 0.55 * hl - up * 0.45 * hh
        mb.ellipsoid(chin, (0.25 * hh, 0.35 * hh, 0.20 * hl), slices=6, stacks=3)
    # The tail, in two: it wags, curls and hangs.
    ta, bend = math.radians(d("tail_up")), math.radians(d("tail_bend"))
    tail0 = np.array([0.0, yb + 0.45 * th, -0.48 * L])
    tl, tt = d("tail"), d("tail_t")
    dir1 = np.array([0.0, math.sin(ta), -math.cos(ta)])
    mid = tail0 + dir1 * 0.5 * tl
    a2 = ta - bend
    dir2 = np.array([0.0, math.sin(a2), -math.cos(a2)])
    end = mid + dir2 * 0.5 * tl
    bushy = "bushy" in feat
    mb.use(FUR, (1.0, 1.0, 1.0), rig.at("tail", tail0))
    if bushy:
        _blob(mb, tail0, mid + dir1 * 0.1 * tl, 1.15 * tt)
    else:
        mb.frustum(tail0 - dir1 * 0.02 * tl, mid, tt, tt * 0.8, 6)
    mb.use(FUR, (1.0, 1.0, 1.0), rig.at("tail2", mid))
    if bushy:
        _blob(mb, mid - dir2 * 0.1 * tl, end, 1.3 * tt)
    else:
        mb.frustum(mid, end, tt * 0.8, tt * 0.3, 6)
    if "tuft" in feat:
        mb.use(FIXED, k.trim.get("tuft", BLACK))
        mb.ellipsoid(end, (2.2 * tt, 2.2 * tt, 0.12 * tl), slices=5, stacks=3)
    # Legs in three, zig-zag as an animal's are.  A paw-walker (dog, cat, squirrel) stands on its
    # toes: the hind leg goes forward to the knee, back to the hock, then down a long foot.  A hoofed
    # animal stands on the tip of a long thin cannon bone, the hock and the fore knee high up.
    hoofed = spec.species in ("cow", "sheep", "moose", "buffalo")
    small = spec.species == "squirrel"
    for prefix, zf, side in (("fl", 0.34, -1.0), ("fr", 0.34, 1.0), ("bl", -0.36, -1.0), ("br", -0.36, 1.0)):
        hind = prefix[0] == "b"
        x = side * 0.60 * tw
        top = yb - 0.15 * th
        H = top
        z0 = zf * L
        if hind and hoofed:
            pts = ((x, top, z0 - 0.02 * H), (x * 1.04, 0.64 * H, z0 + 0.10 * H), (x, 0.38 * H, z0 - 0.12 * H), (x, 0.0, z0 - 0.04 * H))
            radii = (lt * 1.9, lt * 1.15, lt * 0.75, lt * 0.62)
        elif hoofed:
            pts = ((x, top, z0), (x, 0.60 * H, z0 - 0.06 * H), (x, 0.30 * H, z0 - 0.01 * H), (x, 0.0, z0 + 0.02 * H))
            radii = (lt * 1.5, lt * 1.05, lt * 0.75, lt * 0.62)
        elif hind:
            if small:
                # A squirrel's haunch: a big folded thigh and a long foot flat behind it.
                pts = ((x, top, z0 + 0.1 * H), (x * 1.1, 0.55 * H, z0 + 0.45 * H), (x, 0.22 * H, z0 - 0.15 * H),
                       (x, 0.0, z0 + 0.25 * H))
                radii = (lt * 2.6, lt * 1.5, lt * 0.8, lt * 0.7)
            else:
                pts = ((x, top, z0 - 0.02 * H), (x * 1.05, 0.58 * H, z0 + 0.16 * H), (x, 0.27 * H, z0 - 0.12 * H),
                       (x, 0.0, z0 - 0.05 * H))
                radii = (lt * 1.8, lt * 1.0, lt * 0.62, lt * 0.58)
        else:
            pts = ((x, top, z0), (x, 0.56 * H, z0 - 0.10 * H), (x, 0.13 * H, z0 - 0.04 * H), (x, 0.0, z0 + 0.01 * H))
            radii = (lt * 1.6, lt * 0.95, lt * 0.62, lt * 0.58)
        _limb(mb, rig, prefix, pts, radii, coat, k.trim.get("hoof" if hoofed else "paw", HOOF),
              "hoof" if hoofed else "paw")
    tri, parts, bones = mb.arrays()
    parts = _pattern(spec, tri, parts, bones, rig, dict(yb=yb, th=th, L=L, leg=leg, tw=tw))
    return ActorModel(spec.species, tri, parts, bones, rig.names, rig={"family": "quad", "joints": rig.joints,
                                                                       "parents": rig.parents, "yb": yb, "leg": leg,
                                                                       "length": L, "th": th},
                      spec=spec)


def _reptile(spec: AnimalSpec) -> ActorModel:
    k, d = spec.kind, spec.dim
    L, hl, tl = d("trunk"), d("head"), d("tail")
    th, tw, clear, ul, lt = d("th"), d("tw"), d("clear"), d("ul"), d("lt")
    flat = d("flat")
    feat = set(spec.features)
    yb = clear + th
    rig = _Rig(QUAD_BONES, QUAD_PARENTS)
    mb = MeshBuilder()
    # The whole length, from the snout to the tip of the tail, centred on the trunk.
    mb.use(FUR, (1.0, 1.0, 1.0), rig.at("body", (0.0, yb, 0.0)))
    wide = 1.25 if spec.species == "bearded_dragon" else 1.0
    trunk = [_ring(zf * L, yb + dy * th, sx * tw * wide, sy * th, 10, top=flat)
             for zf, dy, sy, sx in ((-0.5, 0.0, 0.85, 0.75), (-0.3, 0.0, 1.0, 0.98), (0.0, 0.0, 1.0, 1.0),
                                    (0.3, 0.0, 0.97, 0.95), (0.5, 0.0, 0.75, 0.70))]
    mb.loft(trunk)
    neck0 = np.array([0.0, yb, 0.5 * L])
    hb = rig.at("head", neck0)
    mb.use(FUR, (1.0, 1.0, 1.0), hb)
    sn = k.dims["snout"]
    head = [_ring(neck0[2] + f * hl, yb + dy * th, sx * tw, sy * th, 8, top=flat)
            for f, dy, sy, sx in ((-0.05, 0.0, 0.72, 0.68), (0.25, 0.05, 0.75, 0.70 if sn < 0.4 else 0.6),
                                  (0.25 + 0.5 * sn, -0.05, 0.45, 0.42 if sn > 0.5 else 0.55),
                                  (1.0, -0.15, 0.28, 0.30 if sn > 0.5 else 0.35))]
    dragon = spec.species == "bearded_dragon"
    if dragon:
        # A bearded dragon's head: a broad wedge, wider at the jaw than its neck, held up; the
        # snout blunt.  (Rings: neck, back of the jaw, cheeks, snout.)
        head = [_ring(neck0[2] + f * hl, yb + dy * th, sx * tw, sy * th, 10, top=0.7)
                for f, dy, sy, sx in ((-0.12, 0.10, 0.70, 0.62), (0.18, 0.30, 0.95, 1.00), (0.55, 0.25, 0.75, 0.80),
                                      (0.88, 0.12, 0.50, 0.48), (1.0, 0.08, 0.30, 0.26))]
    mb.loft(head)
    if dragon:
        # Eyes set into the sides of the head, a ridge over each; spikes behind the jaw.
        mb.use(FIXED, k.trim.get("eye", EYE))
        for s in (-1.0, 1.0):
            mb.ellipsoid(np.array([s * 0.74 * tw, yb + 0.52 * th, neck0[2] + 0.52 * hl]), (0.08 * tw, 0.12 * th, 0.08 * hl),
                         slices=5, stacks=3)
        mb.use(MARKING, (1.0, 1.0, 1.0), hb)
        for s in (-1.0, 1.0):
            for f, a in ((0.05, 0.6), (0.18, 0.3), (0.30, 0.0)):
                c = np.array([s * 0.95 * tw, yb + 0.55 * th, neck0[2] + f * hl])
                _cone(mb, c, c + np.array([s * 0.30 * tw, 0.25 * th + 0.2 * a * th, -0.25 * hl]), 0.10 * th, 3)
    else:
        _eyes(mb, np.array([0.0, yb + 0.55 * th, neck0[2] + 0.3 * hl]), 0.0, 0.5 * tw, 0.0, 0.13 * th,
              k.trim.get("eye", EYE))
    if spec.species == "alligator":
        mb.use(FIXED, k.trim.get("teeth", HORN))
        for s in (-1.0, 1.0):
            for f in np.linspace(0.45, 0.92, 5):
                c = np.array([s * 0.38 * tw * (1.2 - 0.4 * f), yb - 0.15 * th, neck0[2] + f * hl])
                _cone(mb, c, c + np.array([0.0, -0.28 * th, 0.0]), 0.05 * th, 3)
    if "dewlap" in feat:
        mb.use(MARKING, (1.0, 1.0, 1.0), hb)
        mb.frustum(neck0 + np.array([0.0, -0.6 * th, 0.2 * hl]), neck0 + np.array([0.0, -1.5 * th, 0.05 * hl]),
                   0.5 * th, 0.15 * th, 5, squash=0.25, side=(0.0, 0.0, 1.0))
    if "beard" in feat:
        # The beard: a dark pouch under the throat, fringed with spikes all along the jaw line.
        mb.use(MARKING, (1.0, 1.0, 1.0), hb)
        mb.ellipsoid(np.array([0.0, yb - 0.35 * th, neck0[2] + 0.18 * hl]), (0.85 * tw, 0.55 * th, 0.30 * hl),
                     slices=8, stacks=3)
        for f in np.linspace(0.0, 0.75, 7):
            for s in (-1.0, 1.0):
                w = (1.0 - 0.7 * f) * 0.95 * tw
                c = np.array([s * w, yb - 0.10 * th + 0.25 * f * th, neck0[2] + f * hl])
                _cone(mb, c, c + np.array([s * 0.28 * tw, -0.40 * th, -0.05 * hl]), 0.09 * th, 3)
        for f in (0.05, 0.2, 0.35):
            c = np.array([0.0, yb - 0.85 * th, neck0[2] + f * hl])
            _cone(mb, c, c + np.array([0.0, -0.35 * th, -0.08 * hl]), 0.09 * th, 3)
    # Tail: two bones, tapering down onto the ground.
    tail0 = np.array([0.0, yb, -0.5 * L])
    mid = np.array([0.0, yb - 0.45 * th, -0.5 * L - 0.45 * tl])
    end = np.array([0.0, 0.25 * th, -0.5 * L - tl])
    mb.use(FUR, (1.0, 1.0, 1.0), rig.at("tail", tail0))
    mb.loft([_ring(tail0[2] + 0.02, tail0[1], 0.75 * tw, 0.85 * th, 8, top=flat), _ring(mid[2], mid[1], 0.4 * tw, 0.55 * th, 8, top=flat)])
    mb.use(FUR, (1.0, 1.0, 1.0), rig.at("tail2", mid))
    mb.loft([_ring(mid[2] + 0.01, mid[1], 0.4 * tw, 0.55 * th, 8, top=flat), _ring(end[2], end[1], 0.06 * tw, 0.1 * th, 8)])
    # A crest of spines down the back (iguana), scales in rows (alligator), spikes on the flanks (dragon).
    ridge = [("body", -0.5 * L, 0.5 * L, yb, th)]
    if "crest" in feat or "scales" in feat:
        mb.use(MARKING, (1.0, 1.0, 1.0), rig.bone("body"))
        count = 9
        for z in np.linspace(-0.45 * L, 0.45 * L, count):
            c = np.array([0.0, yb + th * flat * 0.95, z])
            _cone(mb, c, c + np.array([0.0, (0.6 if "crest" in feat else 0.25) * th, -0.03 * L]), 0.12 * th, 3)
        mb.bone = rig.bone("tail")
        for z in np.linspace(tail0[2] - 0.05 * tl, mid[2] + 0.05 * tl, 4):
            f = (tail0[2] - z) / (tail0[2] - mid[2])
            c = np.array([0.0, yb - 0.45 * th * f + (0.85 - 0.3 * f) * th * flat, z])
            _cone(mb, c, c + np.array([0.0, (0.45 if "crest" in feat else 0.22) * th, -0.03 * tl]), 0.1 * th, 3)
    if "spikes" in feat:
        # A fringe of soft spikes down each flank, and two rows of small ones either side of the spine.
        mb.use(MARKING, (1.0, 1.0, 1.0), rig.bone("body"))
        for s in (-1.0, 1.0):
            for z in np.linspace(-0.42 * L, 0.38 * L, 11):
                bulge = 1.0 - 0.35 * (2.0 * z / L) ** 2
                c = np.array([s * tw * wide * 0.92 * bulge, yb + 0.05 * th, z])
                _cone(mb, c, c + np.array([s * 0.28 * tw, 0.05 * th, -0.04 * L]), 0.08 * th, 3)
            for z in np.linspace(-0.35 * L, 0.35 * L, 6):
                c = np.array([s * 0.45 * tw * wide, yb + th * flat * 0.92, z])
                _cone(mb, c, c + np.array([s * 0.05 * tw, 0.30 * th, -0.03 * L]), 0.07 * th, 3)
    # Legs: out to the side from the shoulder, then down.
    for prefix, zf, side in (("fl", 0.36, -1.0), ("fr", 0.36, 1.0), ("bl", -0.34, -1.0), ("br", -0.34, 1.0)):
        hip = np.array([side * 0.75 * tw * wide, yb - 0.25 * th, zf * L])
        elbow = np.array([side * (0.75 * tw * wide + ul), yb - 0.15 * th, zf * L - (0.15 if zf < 0 else -0.05) * ul])
        foot = np.array([side * (0.75 * tw * wide + ul * 1.15), 0.0, zf * L + 0.15 * ul])
        mb.use(FUR, (1.0, 1.0, 1.0), rig.at(prefix + "_up", hip))
        mb.frustum(hip, elbow, lt * (1.6 if dragon else 1.4), lt, 6)
        mb.ellipsoid(elbow, (lt, lt, lt), slices=5, stacks=3)
        mb.use(FUR, (1.0, 1.0, 1.0), rig.at(prefix + "_lo", elbow))
        mb.frustum(elbow, foot + np.array([0.0, 0.3 * lt, 0.0]), lt, lt * 0.7, 6)
        # Toes splayed, the hind ones long.
        toes = (-0.9, -0.45, 0.0, 0.45, 0.9) if dragon else (-0.5, 0.0, 0.5)
        reach = (2.6 if zf < 0 else 1.9) * lt if dragon else 1.6 * lt
        for t in toes:
            a = t * 0.9
            mb.frustum(foot + np.array([0.0, 0.3 * lt, 0.0]),
                       foot + np.array([side * 0.4 * lt + math.sin(a) * reach, 0.05 * lt, math.cos(a) * reach]),
                       0.28 * lt, 0.06 * lt, 3)
    tri, parts, bones = mb.arrays()
    parts = _pattern(spec, tri, parts, bones, rig, dict(yb=yb, th=th, L=L, leg=clear, tw=tw))
    return ActorModel(spec.species, tri, parts, bones, rig.names,
                      rig={"family": "reptile", "joints": rig.joints, "parents": rig.parents, "yb": yb, "leg": clear,
                           "length": L + hl + tl, "th": th, "ul": ul}, spec=spec)


def _frog(spec: AnimalSpec) -> ActorModel:
    k = spec.kind
    s = spec.size
    bl, bh, bw = k.dims["body"] * s, k.dims["bh"] * s, k.dims["bw"] * s
    rig = _Rig(QUAD_BONES, QUAD_PARENTS)
    mb = MeshBuilder()
    yb = 0.55 * bh
    # Sat up: the body tilted nose up, round, wide at the hips; head and body one.
    mb.use(FUR, (1.0, 1.0, 1.0), rig.at("body", (0.0, yb, 0.0)))
    tilt = math.radians(22.0)
    rings = []
    for zf, sy, sx in ((-0.5, 0.35, 0.55), (-0.3, 0.9, 0.95), (0.0, 1.0, 1.0), (0.25, 0.85, 0.9), (0.5, 0.35, 0.55)):
        z = zf * bl
        rings.append(_ring(z * math.cos(tilt), yb + z * math.sin(tilt), sx * 0.5 * bw, sy * 0.5 * bh, 10, top=0.8))
    mb.loft(rings)
    head0 = np.array([0.0, yb + 0.22 * bl * math.sin(tilt), 0.22 * bl])
    mb.use(FUR, (1.0, 1.0, 1.0), rig.at("head", head0))
    mb.ellipsoid(head0 + np.array([0.0, 0.0, 0.12 * bl]), (0.42 * bw, 0.28 * bh, 0.3 * bl), slices=8, stacks=4, lowest=-0.6)
    _eyes(mb, head0 + np.array([0.0, 0.32 * bh, 0.12 * bl]), 0.0, 0.3 * bw, 0.0, 0.13 * bw, k.trim.get("eye", EYE))
    mb.use(FIXED, BLACK)
    for sd in (-1.0, 1.0):
        mb.ellipsoid(head0 + np.array([sd * 0.3 * bw, 0.32 * bh, 0.16 * bl]), (0.06 * bw,) * 3, slices=4, stacks=2)
    # Front legs: short, straight down.  Hind legs: thigh forward, shin back, the foot flat forward.
    lt = 0.07 * bw
    for prefix, sd in (("fl", -1.0), ("fr", 1.0)):
        hip = np.array([sd * 0.35 * bw, yb - 0.1 * bh, 0.25 * bl])
        elbow = np.array([sd * 0.45 * bw, 0.35 * bh, 0.32 * bl])
        foot = np.array([sd * 0.45 * bw, 0.0, 0.40 * bl])
        mb.use(FUR, (1.0, 1.0, 1.0), rig.at(prefix + "_up", hip))
        mb.frustum(hip, elbow, lt * 1.2, lt, 5)
        mb.use(FUR, (1.0, 1.0, 1.0), rig.at(prefix + "_lo", elbow))
        mb.frustum(elbow, foot, lt, lt * 0.8, 5)
        mb.frustum(foot, foot + np.array([sd * 0.1 * bw, 0.0, 0.12 * bl]), lt, lt * 0.4, 4, squash=0.3, side=(1.0, 0.0, 0.0))
    for prefix, sd in (("bl", -1.0), ("br", 1.0)):
        hip = np.array([sd * 0.42 * bw, yb - 0.25 * bh, -0.35 * bl])
        knee = np.array([sd * 0.75 * bw, 0.30 * bh, 0.10 * bl])
        heel = np.array([sd * 0.62 * bw, 0.12 * bh, -0.35 * bl])
        mb.use(FUR, (1.0, 1.0, 1.0), rig.at(prefix + "_up", hip))
        mb.frustum(hip, knee, lt * 2.4, lt * 1.4, 6)
        mb.use(FUR, (1.0, 1.0, 1.0), rig.at(prefix + "_lo", knee))
        mb.frustum(knee, heel, lt * 1.4, lt, 6)
        mb.frustum(heel, np.array([sd * 0.85 * bw, 0.0, 0.05 * bl]), lt, lt * 0.5, 4, squash=0.35, side=(1.0, 0.0, 0.0))
    mb.use(FUR, (1.0, 1.0, 1.0), rig.at("tail", (0.0, yb, -0.5 * bl)))
    mb.use(FUR, (1.0, 1.0, 1.0), rig.at("tail2", (0.0, yb, -0.5 * bl)))
    tri, parts, bones = mb.arrays()
    parts = _pattern(spec, tri, parts, bones, rig, dict(yb=yb, th=0.5 * bh, L=bl, leg=0.0, tw=0.5 * bw))
    return ActorModel(spec.species, tri, parts, bones, rig.names,
                      rig={"family": "frog", "joints": rig.joints, "parents": rig.parents, "yb": yb, "leg": 0.0,
                           "length": bl * 1.4, "th": 0.5 * bh}, spec=spec)


def _turtle(spec: AnimalSpec) -> ActorModel:
    k = spec.kind
    s = spec.size
    sl, sh, sw = k.dims["shell"] * s, k.dims["sh"] * s, k.dims["sw"] * s
    leg = k.dims["leg"] * s
    skin = k.trim.get("skin", (0.3, 0.3, 0.2))
    rig = _Rig(QUAD_BONES, QUAD_PARENTS)
    mb = MeshBuilder()
    base = leg + 0.1 * sh
    mb.use(FUR, (1.0, 1.0, 1.0), rig.at("body", (0.0, base + 0.4 * sh, 0.0)))
    # The shell: a dome over a flat plate.
    mb.ellipsoid((0.0, base, 0.0), (0.5 * sw, sh, 0.5 * sl), slices=12, stacks=5, lowest=0.0)
    mb.use(FIXED, k.trim.get("belly", (0.7, 0.6, 0.4)))
    mb.ellipsoid((0.0, base + 0.002, 0.0), (0.48 * sw, 0.25 * sh, 0.48 * sl), slices=12, stacks=2, lowest=-1.0)
    head0 = np.array([0.0, base + 0.15 * sh, 0.42 * sl])
    mb.use(FIXED, skin, rig.at("head", head0))
    hl, nl = k.dims["head"] * s, k.dims["neck"] * s
    neck_end = head0 + np.array([0.0, 0.05 * sh, nl])
    mb.frustum(head0, neck_end, 0.13 * sw, 0.11 * sw, 6)
    mb.ellipsoid(neck_end + np.array([0.0, 0.03 * sh, 0.4 * hl]), (0.13 * sw, 0.12 * sw, 0.55 * hl), slices=6, stacks=3)
    _eyes(mb, neck_end + np.array([0.0, 0.1 * sh, 0.5 * hl]), 0.0, 0.11 * sw, 0.0, 0.025 * sw, k.trim.get("eye", EYE))
    for prefix, zf, sd in (("fl", 0.32, -1.0), ("fr", 0.32, 1.0), ("bl", -0.30, -1.0), ("br", -0.30, 1.0)):
        hip = np.array([sd * 0.32 * sw, base + 0.05 * sh, zf * sl])
        knee = np.array([sd * 0.48 * sw, base, zf * sl + 0.03 * sl])
        foot = np.array([sd * 0.52 * sw, 0.0, zf * sl + 0.06 * sl])
        mb.use(FIXED, skin, rig.at(prefix + "_up", hip))
        mb.frustum(hip, knee, 0.09 * sw, 0.08 * sw, 5)
        mb.use(FIXED, skin, rig.at(prefix + "_lo", knee))
        mb.frustum(knee, foot, 0.08 * sw, 0.07 * sw, 5)
    tail0 = np.array([0.0, base + 0.1 * sh, -0.45 * sl])
    mb.use(FIXED, skin, rig.at("tail", tail0))
    _cone(mb, tail0, tail0 + np.array([0.0, -0.05 * sh, -k.dims["tail"] * s]), 0.06 * sw, 4)
    rig.at("tail2", tail0)
    tri, parts, bones = mb.arrays()
    parts = _pattern(spec, tri, parts, bones, rig, dict(yb=base, th=sh, L=sl, leg=leg, tw=0.5 * sw))
    return ActorModel(spec.species, tri, parts, bones, rig.names,
                      rig={"family": "turtle", "joints": rig.joints, "parents": rig.parents, "yb": base + 0.4 * sh,
                           "leg": leg, "length": sl, "th": sh, "neck": nl + hl}, spec=spec)


def _bird(spec: AnimalSpec) -> ActorModel:
    k = spec.kind
    s = spec.size
    dm = {name: value * s for name, value in k.dims.items() if name != "posture"}
    bl, bh, bw = dm["body"], dm["bh"], dm["bw"]
    feat = set(spec.features)
    trim = dict(k.trim)
    if spec.species == "duck" and "drake" not in feat:
        trim["head"] = None
    rig = _Rig(BIRD_BONES, BIRD_PARENTS)
    mb = MeshBuilder()
    leg = dm["leg"]
    yb = leg + 0.45 * bh
    mb.use(FUR, (1.0, 1.0, 1.0), rig.at("body", (0.0, yb, 0.0)))
    duck = spec.species == "duck"
    shape = ((-0.50, 0.15, 0.25, 0.35), (-0.35, 0.05, 0.75, 0.78), (-0.1, 0.0, 0.97, 1.0), (0.15, 0.02, 1.0, 1.0),
             (0.35, 0.10, 0.82, 0.85), (0.50, 0.25, 0.35, 0.45))
    if duck:
        shape = ((-0.50, 0.25, 0.3, 0.4), (-0.38, 0.05, 0.8, 0.85), (-0.1, 0.0, 1.0, 1.0), (0.2, 0.0, 1.0, 1.0),
                 (0.40, 0.12, 0.75, 0.8), (0.50, 0.3, 0.3, 0.4))
    mb.loft([_ring(zf * bl, yb + dy * bh, sx * 0.5 * bw, sy * 0.5 * bh, 10) for zf, dy, sy, sx in shape])
    # Neck and head on one bone.
    neck0 = np.array([0.0, yb + 0.25 * bh, 0.38 * bl])
    hr = dm["head"]
    head = neck0 + np.array([0.0, dm["neck"] + 0.6 * hr, 0.25 * hr + (0.3 * dm["neck"] if duck else 0.0)])
    hb = rig.at("head", neck0)
    head_colour = trim.get("head")
    mb.use(FIXED if head_colour else FUR, head_colour or (1.0, 1.0, 1.0), hb)
    if dm["neck"] > 0.03:
        mb.frustum(neck0 - np.array([0.0, 0.0, 0.03 * bl]), head, 0.55 * hr * (1.4 if duck else 1.0), 0.6 * hr, 6)
    if "bald" in feat:
        mb.use(FUR, (1.0, 1.0, 1.0), hb)
        mb.ellipsoid(neck0 + np.array([0.0, 0.1 * hr, 0.0]), (0.42 * bw, 0.25 * bh, 0.12 * bl), slices=8, stacks=3)
        mb.use(FIXED, head_colour)
    mb.ellipsoid(head, (0.8 * hr, 0.9 * hr, 1.0 * hr), slices=8, stacks=4)
    _eyes(mb, head + np.array([0.0, 0.25 * hr, 0.3 * hr]), 0.0, 0.72 * hr, 0.0, max(0.14 * hr, 0.003), trim.get("eye", EYE))
    mb.use(FIXED, trim.get("beak", BLACK))
    tip_base = head + np.array([0.0, -0.05 * hr, 0.75 * hr])
    bk, br = dm["beak"], dm["beak_r"]
    if "bill" in feat:
        mb.frustum(tip_base, tip_base + np.array([0.0, -0.25 * hr, bk]), br * 1.3, br * 1.1, 6, squash=0.35,
                   side=(1.0, 0.0, 0.0))
    elif "hooked" in feat:
        mid = tip_base + np.array([0.0, 0.0, 0.7 * bk])
        mb.frustum(tip_base, mid, br, 0.6 * br, 5, squash=0.8, side=(1.0, 0.0, 0.0))
        _cone(mb, mid, mid + np.array([0.0, -0.45 * bk, 0.2 * bk]), 0.6 * br, 4)
    else:
        _cone(mb, tip_base, tip_base + np.array([0.0, -0.1 * bk, bk]), br, 5)
    # Tail: a flat fan.
    tail0 = np.array([0.0, yb + 0.12 * bh, -0.42 * bl])
    mb.use(FIXED if trim.get("tail") else FUR, trim.get("tail") or (1.0, 1.0, 1.0), rig.at("tail", tail0))
    tl = dm["tail"]
    fan = 0.35 * bw + 0.25 * tl
    mb.wedge([(tail0[2] + 0.05 * tl, tail0[1] + 0.01 * bh), (tail0[2] - tl, tail0[1] + 0.05 * bh),
              (tail0[2] - tl, tail0[1] + 0.05 * bh - 0.03 * tl), (tail0[2] + 0.05 * tl, tail0[1] - 0.04 * bh)],
             [0.3 * bw, fan, fan, 0.3 * bw])
    # Wings, out flat along x: the inner part and the hand, both tapering behind.
    half = 0.5 * dm["span"] - 0.35 * bw
    chord = dm["chord"]
    inner = 0.45 * half
    pointed = spec.species in ("crow", "dove", "duck", "songbird", "robin")
    for side, wing, tip in ((-1.0, "wing_l", "tip_l"), (1.0, "wing_r", "tip_r")):
        root = np.array([side * 0.35 * bw, yb + 0.3 * bh, 0.12 * bl])
        elbow = root + np.array([side * inner, 0.0, 0.0])
        end = root + np.array([side * half, 0.0, 0.0])
        t = max(0.012 * chord, 0.002)
        mb.use(FUR, (1.0, 1.0, 1.0), rig.at(wing, root))
        mb.loft([[root + np.array([0.0, dy, dz]) for dz, dy in ((0.30 * chord, 0.0), (0.0, t), (-0.70 * chord, 0.0), (0.0, -t))],
                 [elbow + np.array([0.0, dy, dz]) for dz, dy in ((0.28 * chord, 0.0), (0.0, t), (-0.72 * chord, 0.0), (0.0, -t))]])
        mb.use(FUR, (1.0, 1.0, 1.0), rig.at(tip, elbow))
        far = 0.25 if pointed else 0.75
        mb.loft([[elbow + np.array([0.0, dy, dz]) for dz, dy in ((0.28 * chord, 0.0), (0.0, t), (-0.72 * chord, 0.0), (0.0, -t))],
                 [end + np.array([0.0, dy, dz]) for dz, dy in ((0.15 * chord * far, 0.0), (-0.2 * chord * far, t * 0.5),
                                                               (-0.65 * chord * far - (0.1 * chord if pointed else 0.0), 0.0),
                                                               (-0.2 * chord * far, -t * 0.5))]])
        if not pointed:
            # The finger feathers of a soaring bird.
            for f in range(5):
                z = end[2] - (0.05 + 0.13 * f) * chord * far
                a = end + np.array([0.0, 0.0, z - end[2]])
                mb.frustum(a, a + np.array([side * 0.18 * chord, 0.0, -0.03 * chord * f]), 0.04 * chord, 0.01 * chord, 3,
                           squash=0.2, side=(0.0, 0.0, 1.0))
    # Legs: thin, with three toes forward.
    feet = trim.get("feet", BLACK)
    for side, name in ((-1.0, "leg_l"), (1.0, "leg_r")):
        hip = np.array([side * 0.22 * bw, yb - 0.25 * bh, 0.02 * bl])
        foot = np.array([side * 0.22 * bw, 0.0, 0.04 * bl])
        mb.use(FIXED, feet, rig.at(name, hip))
        mb.frustum(hip, foot, max(0.06 * bw, 0.003), max(0.035 * bw, 0.002), 4)
        toe = max(0.035 * bw, 0.002)
        for a in (-0.45, 0.0, 0.45):
            reach = (0.3 if duck else 0.22) * bl
            mb.frustum(foot + np.array([0.0, toe, 0.0]), foot + np.array([math.sin(a) * reach, toe * 0.5, math.cos(a) * reach]),
                       toe, toe * 0.6, 3)
    tri, parts, bones = mb.arrays()
    parts = _pattern(spec, tri, parts, bones, rig, dict(yb=yb, th=0.5 * bh, L=bl, leg=leg, tw=0.5 * bw))
    return ActorModel(spec.species, tri, parts, bones, rig.names,
                      rig={"family": "bird", "joints": rig.joints, "parents": rig.parents, "yb": yb, "leg": leg,
                           "length": bl + tl, "th": 0.5 * bh, "half_span": half, "posture": k.dims["posture"]},
                      spec=spec)


def _pattern(spec: AnimalSpec, tri: np.ndarray, parts: np.ndarray, bones: np.ndarray, rig: _Rig, m: dict) -> np.ndarray:
    """Which of the coat is marked: each triangle of coat by where it lies on the body."""
    parts = parts.copy()
    n = len(tri) // 3
    if n == 0:
        return parts
    centre = tri[:, :3].reshape(n, 3, 3).mean(axis=1)
    part = parts.reshape(n, 3)[:, 0]
    bone = bones.reshape(n, 3)[:, 0]
    x, y, z = centre[:, 0], centre[:, 1], centre[:, 2]
    yb, th, L, leg, tw = m["yb"], m["th"], m["L"], m["leg"], m["tw"]
    name = lambda b: rig.names[int(b)]
    names = np.array([name(b) for b in bone])
    body, head = names == "body", names == "head"
    tail = np.isin(names, ("tail", "tail2"))
    legs = np.char.find(names.astype(str), "_") > 0
    rng = _rng(spec.seed, "pattern")
    p = spec.pattern
    marked = np.zeros(n, dtype=bool)
    if p == "belly" or p == "breast":
        low = y < yb - (0.15 if spec.family == "bird" else 0.35) * th
        marked = (body & low) | (head & (y < yb + 0.1 * th) & (spec.family == "quad"))
        if p == "breast":
            marked = body & (z > -0.15 * L) & (y < yb + 0.25 * th)
        if spec.family == "bird":
            marked |= body & (z > 0.25 * L) & (y < yb + 0.2 * th)
    elif p == "patches" or p == "spots":
        count, radius = (7, 0.22) if p == "patches" else (14, 0.09)
        scale = max(L, 4.0 * th)
        centres = np.column_stack([rng.uniform(-1.2, 1.2, count) * tw, yb + rng.uniform(-1.0, 1.0, count) * th,
                                   rng.uniform(-0.6, 0.6, count) * L])
        if spec.family == "quad":
            centres = np.vstack([centres, [[rng.uniform(-0.1, 0.1) * tw, leg * rng.uniform(0.2, 0.6), 0.34 * L * rng.choice([-1, 1])]]])
        dist = np.linalg.norm(centre[:, None, :] - centres[None, :, :], axis=2).min(axis=1)
        marked = (dist < radius * scale) & ~head
        if p == "patches" and spec.family == "quad" and rng.random() < 0.6:
            marked |= head & (rng.random() < 0.5)
    elif p == "saddle":
        marked = body & (y > yb + 0.25 * th) & (np.abs(z) < 0.32 * L)
    elif p == "socks":
        marked = legs & (y < 0.45 * max(leg, 1e-3)) | (spec.species == "moose") & legs
    elif p == "face":
        marked = head
    elif p == "front":
        marked = (body & (z > 0.05 * L)) | head | (np.isin(names, ("fl_up", "fr_up")))
    elif p == "tabby":
        marked = (body | tail | legs) & (np.sin(z / max(L, 1e-3) * 15.0) > 0.45)
    elif p == "scutes":
        a = np.arctan2(x, z)
        ring = np.sqrt((x / max(tw, 1e-3)) ** 2 + (z / max(0.5 * L, 1e-3)) ** 2)
        marked = body & ((np.sin(a * 6.0) > 0.55) | (np.abs(ring - 0.55) < 0.08))
    elif p == "bands":
        marked = (body | tail) & (np.sin(z / max(0.1 * L, 1e-3) * 2.4) > 0.55) & (y > yb - 0.2 * th)
    if p == "belly" and spec.family == "reptile":
        down = tri[:, 4].reshape(n, 3)[:, 0]
        marked = (body | tail | head) & (down < -0.3)
    coat = part == int(FUR)
    choose = coat & marked
    parts.reshape(n, 3)[choose] = int(MARKING)
    return parts


@lru_cache(maxsize=96)
def build_animal(spec: AnimalSpec) -> ActorModel:
    """The mesh of ``spec``: coat (``Part.TOP``) and markings (``Part.BOTTOM``) to be painted per animal.

    (Made once for each spec: the same one is handed out again, so do not change it.)"""
    return {"quad": _quad, "reptile": _reptile, "frog": _frog, "turtle": _turtle, "bird": _bird}[spec.family](spec)


# -- posing -------------------------------------------------------------------------------

def _translate(v) -> np.ndarray:
    out = np.eye(4)
    out[:3, 3] = v
    return out


def _scale(sx: float, sy: float = None, sz: float = None) -> np.ndarray:
    return np.diag([sx, sx if sy is None else sy, sx if sz is None else sz])


def _compose(model: ActorModel, local: Dict[str, np.ndarray], root: np.ndarray) -> np.ndarray:
    """Bone matrices from each bone's own turn about its joint, its parent's carried down."""
    names, parents, joints = model.bone_names, model.rig["parents"], model.rig["joints"]
    out = np.tile(np.eye(4), (len(names), 1, 1))
    for i, name in enumerate(names):
        mine = local.get(name)
        if mine is None:
            mine = np.eye(4)
        elif mine.shape == (3, 3):
            mine = about(mine, joints[name])
        out[i] = (root if parents[i] < 0 else out[parents[i]]) @ mine if parents[i] >= 0 else root @ mine
    return out


def _wave(phase: float, offset: float = 0.0) -> float:
    return math.sin(2.0 * math.pi * (phase + offset))


def _lift(phase: float, offset: float = 0.0, duty: float = 0.6) -> float:
    """0 while a foot is on the ground, rising to 1 halfway through its swing."""
    p = (phase + offset) % 1.0
    if p < duty:
        return 0.0
    return math.sin(math.pi * (p - duty) / (1.0 - duty))


def _swing(phase: float, offset: float = 0.0, duty: float = 0.6) -> float:
    """-1 (back) .. 1 (forward): the foot goes back slowly on the ground and forward quickly through the air."""
    p = (phase + offset) % 1.0
    if p < duty:
        return 1.0 - 2.0 * p / duty
    return -1.0 + 2.0 * (p - duty) / (1.0 - duty)


def _reach(spec: AnimalSpec, gait: str, duty: float, hip: float, most: float) -> float:
    """How far each way a leg swings [rad] for a stride the feet do not slide on: on the ground for
    ``duty`` of the loop, the foot goes back as far as the body goes forward."""
    stride = stride_length(spec, gait)
    return float(np.clip(math.asin(min(stride * duty / (2.0 * max(hip, 1e-3)), 0.99)), 0.12, most))


def _quad_pose(model: ActorModel, gait: str, phase: float) -> np.ndarray:
    rig, spec = model.rig, model.spec
    yb, leg, L, th = rig["yb"], rig["leg"], rig["length"], rig["th"]
    centre = np.array([0.0, yb, 0.0])
    local: Dict[str, np.ndarray] = {}
    pitch = bob = roll = 0.0
    head_pitch = head_yaw = 0.0
    tail_up = tail_wag = tail2 = 0.0
    species = spec.species
    if gait in ("idle", "glide"):
        head_yaw = 0.35 * _wave(phase) if species != "cow" else 0.15 * _wave(phase)
        head_pitch = 0.08 * _wave(phase, 0.25) + 0.05
        bob = 0.01 * th * _wave(2.0 * phase)
        tail_wag = (0.55 if species == "dog" else 0.25) * _wave(phase * (4.0 if species == "dog" else 1.0))
        if species == "cat":
            tail2 = 0.3 * _wave(phase, 0.2)
    elif gait == "graze":
        head_pitch = 1.25 + (0.2 if species in ("cow", "sheep", "buffalo", "moose") else 0.4) + 0.06 * _wave(3.0 * phase)
        head_yaw = 0.12 * _wave(phase)
        tail_wag = 0.25 * _wave(phase)
        pitch = 0.05
    elif gait == "alert":
        head_pitch = -0.35
        head_yaw = 0.06 * _wave(phase)
        tail_up = 0.35 if species in ("dog", "cat", "squirrel") else 0.1
        pitch = -0.04
    elif gait == "hide":
        head_pitch = 0.25
        tail_up = -0.25
    legs = {"fl": 0.0, "fr": 0.0, "bl": 0.0, "br": 0.0}
    bend = dict(legs)
    hoofed = species in ("cow", "sheep", "moose", "buffalo")
    bound = species in ("squirrel", "cat")
    if gait == "walk" and species == "squirrel":
        gait = "hop"                            # a squirrel never walks: it bounds, small
    if gait == "walk":
        # Each leg in turn: left hind, left fore, right hind, right fore.
        offsets = {"bl": 0.0, "fl": 0.25, "br": 0.5, "fr": 0.75}
        reach = _reach(spec, "walk", 0.62, yb - 0.15 * th, 0.55)
        for name, off in offsets.items():
            legs[name] = reach * _swing(phase, off, 0.62)
            bend[name] = _lift(phase, off, 0.62)
        bob = 0.015 * th * _wave(2.0 * phase)
        head_pitch = 0.05 + 0.05 * _wave(2.0 * phase)
        tail_wag = 0.2 * _wave(phase)
        roll = 0.02 * _wave(phase)
    elif gait in ("run", "fly", "hop"):
        # A gallop, or a bound for the small: the fore pair and the hind pair, each a little apart.
        offsets = {"fl": 0.0, "fr": 0.08, "bl": 0.5, "br": 0.58} if not bound else {"fl": 0.0, "fr": 0.03, "bl": 0.5, "br": 0.53}
        reach = _reach(spec, "walk" if gait == "hop" else "run", 0.45, yb - 0.15 * th,
                       0.85 if bound else (0.5 if hoofed else 0.85))
        for name, off in offsets.items():
            legs[name] = reach * _swing(phase, off, 0.45)
            bend[name] = _lift(phase, off, 0.45)
        # The back arches as the hind legs come under, and stretches out as they push off.
        # Nose down as the fore feet land and take the weight, up as the hind legs drive.
        pitch = (0.22 if bound else (0.06 if hoofed else 0.12)) * _wave(phase, 0.2) * (0.6 if gait == "hop" else 1.0)
        bob = (0.12 if bound else (0.05 if hoofed else 0.08)) * (th + leg) * max(_wave(phase, 0.1), -0.3) \
            * (0.6 if gait == "hop" else 1.0)
        head_pitch = -0.15 + 0.12 * _wave(phase, 0.1)
        tail_up = 0.35 if species in ("dog", "squirrel", "cat") else 0.15
        tail_wag = 0.1 * _wave(phase)
    fast = gait in ("run", "fly", "hop")
    for name in legs:
        hind = name[0] == "b"
        swing, lift = legs[name], bend[name]
        # Forward is a negative turn about x.  Lifted, a leg folds at every joint: a hind leg's
        # knee comes forward, the hock folds and the foot trails, toes down; a foreleg's wrist
        # folds right back, the paw flipped up behind.  Reaching forward (late in the swing) it
        # straightens again.
        reach_out = max(0.0, swing) * (1.0 - lift)
        if hind:
            # (At a gallop a hind leg works further back: driving out behind, not under, the body.)
            back = 0.25 if gait == "run" and not hoofed else (0.12 if gait == "run" else 0.0)
            local[name + "_up"] = rot_x(-swing + back - (0.35 if fast else 0.25) * lift)
            local[name + "_lo"] = rot_x((0.9 if fast else 0.7) * lift)
            local[name + "_ft"] = rot_x(-(0.5 if fast else 0.35) * lift + 0.15 * reach_out)
        else:
            local[name + "_up"] = rot_x(-swing)
            local[name + "_lo"] = rot_x(-(0.5 if fast else 0.3) * lift)
            local[name + "_ft"] = rot_x((1.7 if fast else 1.2) * lift * (0.7 if hoofed else 1.0))
    if gait == "hide" and species in ("dog", "cat", "squirrel", "sheep"):
        # Down low, legs folded under: knees forward, feet back beneath the body.
        bob = -0.55 * leg
        for name in legs:
            hind = name[0] == "b"
            if hind:
                local[name + "_up"] = rot_x(-1.2)
                local[name + "_lo"] = rot_x(1.2)
                local[name + "_ft"] = rot_x(0.6)
            else:
                local[name + "_up"] = rot_x(0.4)
                local[name + "_lo"] = rot_x(-1.4)
                local[name + "_ft"] = rot_x(0.0)
    elif gait == "hide":
        # Too big to hide: stood still, head low, watching.
        head_pitch, tail_up = 0.45, 0.0
    local["head"] = rot_y(head_yaw) @ rot_x(head_pitch)
    local["tail"] = rot_y(tail_wag) @ rot_x(tail_up)
    local["tail2"] = rot_x(tail2) @ rot_y(0.6 * tail_wag)
    root = about(rot_x(-pitch) @ rot_z(roll), centre + np.array([0.0, bob, 0.0]), centre)
    return _compose(model, local, root)


SPLAY = 0.45


def _reptile_pose(model: ActorModel, gait: str, phase: float) -> np.ndarray:
    rig = model.rig
    yb, th, ul = rig["yb"], rig["th"], rig["ul"]
    centre = np.array([0.0, yb, 0.0])
    local: Dict[str, np.ndarray] = {}
    sway = head_yaw = head_pitch = rise = 0.0
    legs = {"fl": (0.0, 0.0), "fr": (0.0, 0.0), "bl": (0.0, 0.0), "br": (0.0, 0.0)}
    tail_yaw = 0.0
    if gait in ("idle", "glide", "graze"):
        rise = -0.62 * (yb - th)                # belly on the ground
        head_yaw = 0.2 * _wave(phase)
        head_pitch = (0.12 if gait == "graze" else -0.05) + 0.03 * _wave(2.0 * phase)
        tail_yaw = 0.06 * _wave(phase, 0.3)
    elif gait == "alert":
        head_pitch, rise = -0.3, 0.35 * th
    elif gait == "hide":
        rise = -0.6 * (yb - th)
    if gait in ("walk", "run", "fly"):
        fast = gait != "walk"
        # Diagonal pairs, the body bending side to side between them.
        sway = (0.16 if fast else 0.12) * _wave(phase)
        tail_yaw = -1.6 * sway
        head_yaw = -0.6 * sway
        reach = 0.6 if fast else 0.45
        for name, off in (("fl", 0.0), ("br", 0.0), ("fr", 0.5), ("bl", 0.5)):
            legs[name] = (reach * _swing(phase, off, 0.55), 0.5 * _lift(phase, off, 0.55))
        rise = (0.6 if fast else 0.2) * th
    for name, (swing, lift) in legs.items():
        side = -1.0 if name[1] == "l" else 1.0
        # Swing forward and back about the vertical; lift by raising the elbow.
        local[name + "_up"] = rot_y(-side * swing if name[0] == "f" else -side * swing) @ rot_z(side * lift)
        local[name + "_lo"] = rot_z(-side * (0.3 * rise / max(ul, 1e-3)) * 0.0)
    if gait == "hide" or rise < 0.0:
        # Lying down: the legs splayed out to the sides, the feet still on the ground.
        for name in legs:
            side = -1.0 if name[1] == "l" else 1.0
            local[name + "_up"] = rot_z(side * (0.5 if gait == "hide" else 0.0)) @ local[name + "_up"]
            if gait != "hide":
                local[name + "_up"] = rot_z(side * SPLAY) @ local[name + "_up"]
                local[name + "_lo"] = rot_z(-side * SPLAY)
    local["head"] = rot_y(head_yaw) @ rot_x(head_pitch)
    local["tail"] = rot_y(tail_yaw)
    local["tail2"] = rot_y(1.2 * tail_yaw) @ rot_x(0.08 if rise < 0.0 else 0.0)
    root = about(rot_y(sway), centre + np.array([0.0, rise, 0.0]), centre)
    return _compose(model, local, root)


def _frog_pose(model: ActorModel, gait: str, phase: float) -> np.ndarray:
    rig = model.rig
    yb, L = rig["yb"], rig["length"]
    centre = np.array([0.0, yb, 0.0])
    local: Dict[str, np.ndarray] = {}
    pitch = lift = forward = 0.0
    if gait in ("idle", "graze", "glide"):
        lift = 0.02 * yb * _wave(2.0 * phase)                    # the throat going in and out
        local["head"] = rot_x(0.03 * _wave(phase))
    elif gait == "alert":
        pitch, lift = 0.15, 0.15 * yb
    elif gait == "hide":
        lift = -0.35 * yb
        pitch = -0.1
    else:
        # A hop: the back legs straighten, it flies flat, and folds them again to land.
        big = gait in ("run", "fly")
        p = phase % 1.0
        air = max(0.0, math.sin(math.pi * min(p / 0.55, 1.0))) if p < 0.55 else 0.0
        out = air
        lift = (0.9 if big else 0.4) * L * 0.5 * air
        pitch = 0.35 * air                       # stretched out flat, nose first
        for name, sd in (("bl", -1.0), ("br", 1.0)):
            local[name + "_up"] = rot_x(1.3 * out) @ rot_y(sd * 0.3 * out)
            local[name + "_lo"] = rot_x(1.4 * out)
        for name in ("fl", "fr"):
            local[name + "_up"] = rot_x(-0.6 * out)
    root = about(rot_x(pitch), centre + np.array([0.0, lift, forward]), centre)
    return _compose(model, local, root)


def _turtle_pose(model: ActorModel, gait: str, phase: float) -> np.ndarray:
    rig = model.rig
    yb, reach = rig["yb"], rig["neck"]
    centre = np.array([0.0, yb, 0.0])
    local: Dict[str, np.ndarray] = {}
    joints = rig["joints"]
    if gait == "hide":
        # Into the shell: head back, legs drawn in, all made small at the shell's edge.
        local["head"] = about(_scale(0.35), joints["head"] - np.array([0.0, 0.0, 0.6 * reach]), joints["head"])
        for name in ("fl", "fr", "bl", "br"):
            j = joints[name + "_up"]
            local[name + "_up"] = about(_scale(0.35), j + np.array([-0.5 * j[0], 0.02, 0.0]), j)
        local["tail"] = about(_scale(0.3), joints["tail"], joints["tail"])
        root = about(np.eye(3), centre - np.array([0.0, 0.6 * (yb - rig["th"] * 0.4), 0.0]), centre)
        return _compose(model, local, root)
    head_yaw = 0.0
    if gait in ("idle", "graze", "glide", "alert"):
        head_yaw = 0.3 * _wave(phase)
        local["head"] = rot_y(head_yaw) @ rot_x(0.15 if gait == "graze" else (-0.25 if gait == "alert" else 0.0))
    else:
        for name, off in (("fl", 0.0), ("br", 0.0), ("fr", 0.5), ("bl", 0.5)):
            side = -1.0 if name[1] == "l" else 1.0
            local[name + "_up"] = rot_y(-side * 0.45 * _swing(phase, off, 0.6)) @ rot_z(side * 0.3 * _lift(phase, off, 0.6))
        local["head"] = rot_y(0.08 * _wave(phase))
    root = about(rot_z(0.03 * _wave(phase)) if gait in ("walk", "run", "fly") else np.eye(3), centre, centre)
    return _compose(model, local, root)


def _bird_pose(model: ActorModel, gait: str, phase: float) -> np.ndarray:
    rig, spec = model.rig, model.spec
    kind = spec.kind
    yb, leg, half = rig["yb"], rig["leg"], rig["half_span"]
    joints = rig["joints"]
    centre = np.array([0.0, yb, 0.0])
    local: Dict[str, np.ndarray] = {}
    posture = math.radians(rig["posture"])
    pitch, bob, roll = posture, 0.0, 0.0
    head_pitch = head_yaw = 0.0
    tail = 0.0
    folded = True
    flap = tip = 0.0
    leg_l = leg_r = 0.0
    if gait == "idle":
        # Jerky looks about: the head held, then turned.
        step = math.floor(phase * 4.0)
        head_yaw = (0.6, -0.2, 0.4, -0.5)[int(step) % 4]
        head_pitch = -posture * 0.6
        tail = 0.15 * max(0.0, _wave(phase * 2.0)) ** 8
    elif gait == "graze":
        # Pecking: body tipped forward, the head down to the ground and up again.
        pitch = -0.35
        peck = max(0.0, _wave(2.0 * phase)) ** 2
        head_pitch = 0.6 + 0.9 * peck
        tail = 0.25
    elif gait == "alert":
        pitch = posture + 0.25 * max(0.0, 1.0 - posture / 0.6)    # up tall (a hawk is already)
        head_pitch = -pitch
        head_yaw = 0.15 * _wave(phase)
    elif gait == "hide":
        bob = -0.4 * leg
        head_pitch = 0.2 - posture
        pitch = posture * 0.5
    elif gait in ("walk", "run"):
        fast = gait == "run"
        if kind.hops:
            p = phase % 1.0
            air = math.sin(math.pi * p)
            bob = (0.8 if fast else 0.5) * leg * air
            leg_l = leg_r = -0.5 * air
            head_pitch = -posture * 0.5
        else:
            leg_l = 0.45 * _swing(phase, 0.0, 0.55)
            leg_r = 0.45 * _swing(phase, 0.5, 0.55)
            # Head bobbing: thrust forward, then held while the body catches up.
            head_pitch = -posture * 0.6 + 0.15 * _wave(2.0 * phase)
            roll = (0.10 if spec.species == "duck" else 0.04) * _wave(phase)
            bob = 0.05 * leg * abs(_wave(phase))
        if fast:
            pitch = posture * 0.5
            # Wings half open for balance: held, with a slow pump once a stride (less for the big).
            folded, flap = False, 0.35 + (0.12 if half > 0.4 else 0.18) * _wave(phase)
            tip = -0.2
        tail = 0.05
    elif gait in ("fly", "glide"):
        pitch = 0.0
        folded = False
        if gait == "fly":
            flap = 0.35 + 0.75 * _wave(phase)
            tip = 0.45 * _wave(phase, -0.15)
        else:
            dihedral = 0.22 if spec.species == "vulture" else 0.06
            flap = dihedral + 0.04 * _wave(phase)
            tip = 0.05 * _wave(phase, 0.2) - (0.08 if spec.species == "vulture" else 0.0)
            roll = 0.06 * _wave(phase, 0.1)
        leg_l = leg_r = 1.3
        head_pitch = 0.1
        tail = -0.05
    # Legs stand straight under a body that leans.
    local["leg_l"] = rot_x(pitch - leg_l * 0.9) if gait not in ("fly", "glide") else rot_x(1.4)
    local["leg_r"] = rot_x(pitch - leg_r * 0.9) if gait not in ("fly", "glide") else rot_x(1.4)
    if gait == "hide":
        local["leg_l"] = local["leg_r"] = rot_x(pitch) @ _scale(1.0, 0.6, 1.0)
    if gait in ("fly", "glide"):
        local["leg_l"] = local["leg_r"] = rot_x(1.4) @ _scale(0.6)
    span = max(half, 1e-3)
    for side, wing, tipname in ((-1.0, "wing_l", "tip_l"), (1.0, "wing_r", "tip_r")):
        if folded:
            # Folded along the flank, back to the tail: the whole wing made short enough to fit.
            fit = (0.48 * rig["length"]) / span
            local[wing] = rot_y(side * 1.45) @ rot_x(0.0) @ rot_z(side * -0.12) @ np.diag([fit, 1.0, 1.0])
            local[tipname] = np.eye(3)
        else:
            local[wing] = rot_z(side * flap) @ rot_y(side * -0.05)
            local[tipname] = rot_z(side * tip)
    local["head"] = rot_y(head_yaw) @ rot_x(head_pitch)
    # A bird sitting upright (a hawk) holds its tail back off the ground.
    if gait in ("idle", "alert"):
        tail += max(0.0, pitch - 0.35) * 1.1
    local["tail"] = rot_x(tail)
    root = about(rot_x(-pitch) @ rot_z(roll), centre + np.array([0.0, bob, 0.0]), centre)
    return _compose(model, local, root)


def pose_animal(model: ActorModel, gait: str = "idle", phase: float = 0.0) -> np.ndarray:
    """Bone matrices of ``model`` ``phase`` (0..1) of the way through its ``gait`` (one of :data:`GAITS`)."""
    family = model.rig["family"]
    return {"quad": _quad_pose, "reptile": _reptile_pose, "frog": _frog_pose, "turtle": _turtle_pose,
            "bird": _bird_pose}[family](model, gait, float(phase) % 1.0)


def _hip(spec: AnimalSpec) -> float:
    """Height of the hip (or the body, for the low and the winged) over the ground [m]."""
    if spec.family == "quad":
        return spec.dim("leg") + 0.75 * spec.dim("th")
    if spec.family == "bird":
        return spec.kind.dims["leg"] * spec.size * 1.5
    if spec.family == "frog":
        return 0.6 * spec.length
    return max(0.5 * spec.height, 0.03)


def cadence(spec: AnimalSpec, gait: str) -> Tuple[float, float]:
    """Loops a second of a walk or a run at the kind's own pace, and how that grows with speed
    (loops per second go as speed to this power: the rest of a quicker pace is a longer stride).

    Animals step at a rate set by their size, about as a pendulum their legs' length would swing:
    small ones scurry, big ones stride.  A walk steps at ~1.3/sqrt(hip height) a second, a gallop
    at ~2.1/sqrt(hip height): a medium dog walks at 1.8 and gallops at 3; a cow 1.2 and 2."""
    H = max(_hip(spec), 0.03)
    k = spec.kind
    if spec.family == "bird":
        return ((1.1 if gait == "walk" else 1.7) / math.sqrt(H), 0.5)
    if spec.family == "frog":
        return ((0.9 if gait == "walk" else 1.4) / math.sqrt(H), 0.3)
    if spec.family in ("reptile", "turtle"):
        return ((0.9 if gait == "walk" else 1.6) / math.sqrt(H), 0.5)
    if gait == "walk":
        return (1.3 / math.sqrt(H), 0.5)
    return (2.1 / math.sqrt(H), 0.3)


def loop_rate(spec: AnimalSpec, gait: str, speed: float = 0.0) -> float:
    """Loops a second: by speed for walking and running, set for the rest."""
    k = spec.kind
    if gait == "fly":
        return k.flap_hz
    if gait == "glide":
        return 0.25
    if gait in ("walk", "run"):
        base, power = cadence(spec, gait)
        pace = k.walk if gait == "walk" else k.run
        return base * (max(speed, 0.05) / max(pace, 0.05)) ** power
    if gait == "graze":
        return 0.9 if spec.family == "bird" else 0.35
    if gait == "idle":
        if spec.family == "bird":
            return 0.6
        # Small animals fidget: a dog's look about and tail wag come round in two seconds, a cow's in four.
        return float(np.clip(0.35 / math.sqrt(max(_hip(spec), 0.05)), 0.25, 0.9))
    return 0.3


def stride_length(spec: AnimalSpec, gait: str, speed: Optional[float] = None) -> float:
    """Metres covered in one loop of ``gait`` at ``speed`` (the kind's own pace if not given); 0 for
    loops on the spot."""
    if gait not in ("walk", "run"):
        return 0.0
    if speed is None:
        speed = spec.kind.walk if gait == "walk" else spec.kind.run
    return max(speed, 0.05) / loop_rate(spec, gait, speed)


__all__ = ["ANIMALS", "AnimalSpec", "BIRDS", "BIRD_BONES", "CYCLE_ROWS", "GAITS", "KINDS", "Kind", "QUAD_BONES",
           "SPECIES", "Temperament", "build_animal", "cadence", "loop_rate", "pose_animal", "random_animal_spec",
           "random_temperament", "stride_length"]

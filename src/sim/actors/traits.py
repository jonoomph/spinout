"""How each driver, walker and cyclist behaves: random traits from a seed.

    driver = random_driver(42)                 # for a car; kind="semi" for a truck
    driver.target_speed(limit_mps=20.1)        # what they cruise at on a 45 mph road
    walker = random_walker(7, person_spec)
    cyclist = random_cyclist_traits(3)

Nothing here moves anything: these are the numbers a traffic model reads.
Most drivers are ordinary; a few are fast, timid, drunk or looking at a phone,
and ``mix`` turns the share of those up or down (``"calm"``, ``"normal"``,
``"chaotic"``).
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

MPH = 0.44704

# How much more often the rare things happen in each mix.
MIXES: Dict[str, float] = {"calm": 0.3, "normal": 1.0, "chaotic": 4.0}


@dataclass(frozen=True)
class DriverTraits:
    """One driver.

    Speed
      speed_offset_mph: how far over (or under) the limit they cruise
      accel_mps2, decel_mps2: how hard they pull away and how hard they brake by choice
      max_brake_mps2: the hardest they (and the vehicle) can brake
      corner_g: sideways acceleration they accept in a bend [g]
    Following
      headway_s: the time gap they keep to the vehicle ahead
      min_gap_m: the space they leave when stopped
      reaction_s: delay before they respond to what the vehicle ahead does
    Lanes
      politeness: 0 takes any gap, 1 never makes another driver brake
      lane_change_per_km: how often they change lane for no need
      cut_in_gap_s: the smallest gap they will pull into
      signals: share of lane changes and turns they indicate
    Rules
      stop_sign: "full", "rolling" or "run", with ``rolling_mps`` the speed of a rolling stop
      amber_go_s: they carry on through a light that turned amber when this close [s]
      red_run_per_light: chance of driving through a red light they could have stopped for
    Attention
      impairment: 0 sober to 1 very drunk; sets ``wander_m`` and ``wander_period_s``,
        the size and slowness of their drift in the lane
      distraction: 0 attentive to 1 mostly looking elsewhere; sets how often
        (``glance_per_min``) and for how long (``glance_s``) they stop reacting
      phantom_brake_per_hour: how often they brake for nothing
    Lights
      headlights_at_night: whether they remember their lights
      high_beams: whether they leave the high beams on
    """

    seed: int
    profile: str
    aggression: float
    speed_offset_mph: float
    accel_mps2: float
    decel_mps2: float
    max_brake_mps2: float
    corner_g: float
    headway_s: float
    min_gap_m: float
    reaction_s: float
    politeness: float
    lane_change_per_km: float
    cut_in_gap_s: float
    signals: float
    stop_sign: str
    rolling_mps: float
    amber_go_s: float
    red_run_per_light: float
    impairment: float
    wander_m: float
    wander_period_s: float
    distraction: float
    glance_per_min: float
    glance_s: float
    phantom_brake_per_hour: float
    headlights_at_night: bool
    high_beams: bool

    def target_speed(self, limit_mps: float) -> float:
        """The speed they cruise at where the limit is ``limit_mps`` [m/s]."""
        return max(2.0, limit_mps + self.speed_offset_mph * MPH)


@dataclass(frozen=True)
class WalkerTraits:
    """One person on foot.

      walk_mps, run_mps: their paces
      waits_for_signal: share of red crossings they wait at
      gap_s: the gap in traffic they need before stepping out
      jaywalk_per_km: how often they cross away from a crossing
      looks: chance they check for traffic before crossing at all
      hesitates: chance they stop or turn back part of the way over
      runs_across: chance they run the crossing rather than walk it
      distraction: 0 attentive to 1 on the phone; they notice cars late
      impairment: 0 sober to 1 staggering; sets ``wander_m`` across the path
      stands_in_road_per_hour: how often they stop in the roadway
    """

    seed: int
    profile: str
    walk_mps: float
    run_mps: float
    waits_for_signal: float
    gap_s: float
    jaywalk_per_km: float
    looks: float
    hesitates: float
    runs_across: float
    distraction: float
    impairment: float
    wander_m: float
    stands_in_road_per_hour: float


@dataclass(frozen=True)
class CyclistTraits:
    """One person on a bicycle.

      cruise_mps: their pace on the flat
      rides_on: "road", "sidewalk" or "either"
      stops_at_signs, stops_at_red: share of each they stop for
      wobble_m: how far they weave
      signals: share of turns they signal by hand
      lights_at_night: whether the bike is lit
      wrong_way: whether they ride against the traffic
    """

    seed: int
    profile: str
    cruise_mps: float
    rides_on: str
    stops_at_signs: float
    stops_at_red: float
    wobble_m: float
    signals: float
    lights_at_night: bool
    wrong_way: bool


def _rng(seed: int, tag: str) -> np.random.Generator:
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, zlib.crc32(tag.encode())])


def _rare(mix: str) -> float:
    if mix not in MIXES:
        raise ValueError(f"unknown mix {mix!r}; choose from {tuple(MIXES)}")
    return MIXES[mix]


def random_driver(seed: int, kind: str = "sedan", mix: str = "normal") -> DriverTraits:
    """The driver of ``seed`` in a vehicle of ``kind`` (heavy vehicles are slower and gentler)."""
    rng = _rng(seed, "driver")
    rare = _rare(mix)
    heavy = {"semi": 1.0, "box_truck": 0.7, "step_van": 0.5, "van": 0.25}.get(kind, 0.0)
    bike = kind == "motorcycle"

    aggression = float(rng.beta(2.0, 3.2))                       # 0 timid, 1 pushy; most a little under half
    drunk = rng.random() < min(0.6, 0.02 * rare)
    impairment = float(rng.uniform(0.3, 1.0)) if drunk else 0.0
    distracted = rng.random() < min(0.7, 0.08 * rare)
    distraction = float(rng.uniform(0.25, 1.0)) if distracted else float(rng.uniform(0.0, 0.08))

    # Speed: a spread about a few mph over, almost always within 10 either way.
    offset = rng.normal(2.0 + 9.0 * (aggression - 0.38), 2.6) - 4.0 * heavy + (2.0 if bike else 0.0)
    if drunk:
        offset += rng.normal(0.0, 5.0)
    if rng.random() < 0.015 * rare:
        offset += rng.uniform(10.0, 22.0)                       # the occasional real speeder
    if rng.random() < 0.02 * rare:
        offset -= rng.uniform(8.0, 15.0)                        # and the occasional crawler

    headway = float(np.clip(rng.lognormal(np.log(1.55 - 1.0 * (aggression - 0.38)), 0.28) + 0.5 * heavy, 0.45, 4.0))
    reaction = float(np.clip(rng.normal(1.0, 0.22) + 0.9 * impairment + 0.5 * distraction, 0.45, 3.5))
    stop_roll = rng.random()
    run_share, roll_share = 0.015 * rare + 0.05 * impairment, 0.22 + 0.25 * aggression
    stop_sign = "run" if stop_roll < run_share else "rolling" if stop_roll < run_share + roll_share else "full"
    profile = ("drunk" if drunk else "distracted" if distracted else "aggressive" if aggression > 0.68
               else "timid" if aggression < 0.14 else "ordinary")
    return DriverTraits(
        seed=seed, profile=profile, aggression=aggression,
        speed_offset_mph=float(np.clip(offset, -20.0, 30.0)),
        accel_mps2=float(np.clip(rng.normal(1.5 + 1.6 * aggression, 0.3), 0.6, 4.0) * (1.0 - 0.6 * heavy) * (1.3 if bike else 1.0)),
        decel_mps2=float(np.clip(rng.normal(2.0 + 1.6 * aggression, 0.35), 1.2, 4.5) * (1.0 - 0.3 * heavy)),
        max_brake_mps2=float(rng.uniform(7.0, 9.5) * (1.0 - 0.35 * heavy)),
        corner_g=float(np.clip(rng.normal(0.22 + 0.25 * aggression, 0.05), 0.12, 0.6) * (1.0 - 0.4 * heavy)),
        headway_s=headway,
        min_gap_m=float(np.clip(rng.normal(2.2 - 1.0 * aggression, 0.5), 0.6, 4.5) + 1.0 * heavy),
        reaction_s=reaction,
        politeness=float(np.clip(rng.normal(0.55 - 0.6 * (aggression - 0.38), 0.18), 0.0, 1.0)),
        lane_change_per_km=float(np.clip(rng.gamma(1.5, 0.12) * (0.4 + 2.0 * aggression) * (1.0 - 0.6 * heavy), 0.0, 3.0)),
        cut_in_gap_s=float(np.clip(1.6 - 1.4 * aggression + rng.normal(0.0, 0.2), 0.25, 2.5)),
        signals=float(np.clip(rng.beta(5.0, 1.6) - 0.3 * impairment - 0.2 * distraction, 0.0, 1.0)),
        stop_sign=stop_sign,
        rolling_mps=float(rng.uniform(1.0, 4.0) + 2.0 * aggression),
        amber_go_s=float(np.clip(rng.normal(2.2 + 2.0 * aggression, 0.6), 0.5, 5.5)),
        red_run_per_light=float(np.clip(0.002 * rare + 0.02 * rare * max(0.0, aggression - 0.6) + 0.08 * impairment
                                        + 0.04 * distraction, 0.0, 0.5)),
        impairment=impairment,
        wander_m=float(0.06 + 0.10 * rng.random() + 0.75 * impairment + 0.30 * distraction),
        wander_period_s=float(rng.uniform(4.0, 9.0) + 8.0 * impairment),
        distraction=distraction,
        glance_per_min=float(0.3 + 6.0 * distraction * rng.uniform(0.6, 1.4)),
        glance_s=float(0.6 + 3.0 * distraction * rng.uniform(0.5, 1.3)),
        phantom_brake_per_hour=float(rng.gamma(1.2, 0.5) * rare * (1.0 + 4.0 * impairment + 2.0 * distraction)),
        headlights_at_night=bool(rng.random() > 0.01 * rare + 0.15 * impairment),
        high_beams=bool(rng.random() < 0.02 * rare),
    )


def random_walker(seed: int, person=None, mix: str = "normal") -> WalkerTraits:
    """The walker of ``seed``; ``person`` (a :class:`PersonSpec`) sets their pace, age and phone."""
    rng = _rng(seed, "walker")
    rare = _rare(mix)
    age = getattr(person, "age", "adult")
    walk = float(getattr(person, "walk_speed", np.clip(rng.normal(1.35, 0.18), 0.7, 2.0)))
    phone = "phone" in getattr(person, "accessories", ())
    drunk = age in ("adult", "elder") and (getattr(person, "sway", 0.0) > 0.25 or rng.random() < min(0.5, 0.02 * rare))
    impairment = float(rng.uniform(0.3, 1.0)) if drunk else 0.0
    distraction = float(rng.uniform(0.5, 1.0)) if phone else float(rng.uniform(0.0, 0.2)) * (2.0 if age == "child" else 1.0)
    careful = {"child": 0.55, "teen": 0.6, "adult": 0.8, "elder": 0.92}[age]
    profile = "drunk" if drunk else "distracted" if distraction > 0.45 else "child" if age == "child" else "ordinary"
    return WalkerTraits(
        seed=seed, profile=profile, walk_mps=walk,
        run_mps=float(walk * rng.uniform(2.2, 3.2) * (0.6 if age == "elder" else 1.0)),
        waits_for_signal=float(np.clip(rng.beta(6.0, 1.5) * careful / 0.8 - 0.3 * impairment, 0.0, 1.0)),
        gap_s=float(np.clip(rng.normal(5.5, 1.4) * (1.25 if age == "elder" else 1.0) - 2.5 * impairment - 1.5 * distraction, 1.0, 12.0)),
        jaywalk_per_km=float(rng.gamma(1.2, 0.25) * rare * (1.6 - careful)),
        looks=float(np.clip(careful + rng.normal(0.1, 0.08) - 0.5 * distraction - 0.3 * impairment, 0.05, 1.0)),
        hesitates=float(np.clip(rng.beta(1.2, 9.0) * rare + (0.1 if age == "elder" else 0.0), 0.0, 0.8)),
        runs_across=float(np.clip(rng.beta(1.5, 6.0) + (0.25 if age in ("child", "teen") else 0.0)
                                  - (0.2 if age == "elder" else 0.0), 0.0, 1.0)),
        distraction=float(min(distraction, 1.0)), impairment=impairment,
        wander_m=float(0.05 + 0.1 * rng.random() + 0.6 * impairment + 0.1 * distraction),
        stands_in_road_per_hour=float(rng.gamma(1.0, 0.05) * rare * (1.0 + 20.0 * impairment)),
    )


def random_cyclist_traits(seed: int, person=None, mix: str = "normal") -> CyclistTraits:
    """The cyclist of ``seed``; a child rides slower and keeps to the sidewalk."""
    rng = _rng(seed, "cyclist_traits")
    rare = _rare(mix)
    age = getattr(person, "age", "adult")
    child = age == "child"
    pace = {"child": 3.0, "teen": 5.0, "adult": 5.6, "elder": 4.0}[age]
    daring = float(rng.beta(2.0, 3.0))
    return CyclistTraits(
        seed=seed, profile="child" if child else "daring" if daring > 0.65 else "ordinary",
        cruise_mps=float(np.clip(rng.normal(pace + 3.0 * (daring - 0.4), 0.8), 1.8, 11.0)),
        rides_on="sidewalk" if child else str(rng.choice(["road", "sidewalk", "either"], p=[0.5, 0.25, 0.25])),
        stops_at_signs=float(np.clip(rng.beta(2.0, 2.0) - 0.4 * (daring - 0.4), 0.0, 1.0)),
        stops_at_red=float(np.clip(rng.beta(6.0, 1.5) - 0.5 * (daring - 0.4), 0.0, 1.0)),
        wobble_m=float(0.08 + 0.25 * rng.random() + (0.2 if child else 0.0)),
        signals=float(rng.beta(1.5, 3.0)),
        lights_at_night=bool(rng.random() < 0.55),
        wrong_way=bool(rng.random() < min(0.6, 0.04 * rare)),
    )


__all__ = [
    "CyclistTraits", "DriverTraits", "MIXES", "MPH", "WalkerTraits", "random_cyclist_traits", "random_driver",
    "random_walker",
]

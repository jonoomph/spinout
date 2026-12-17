"""What the sky is like on a given day: its colours, clouds, haze, moon and stars.

Every world gets its own ``SkyLook``, drawn from the world's seed, so the sky
varies as everything else does: a crisp deep-blue day or a pale hazy one, no
cloud or a full deck, small puffs or great banks with streaks of high cirrus
above, a sunset in gold, orange, crimson or pink, a moon at any phase or none,
and anything from no stars to the thousands of a dark country night.

Colours here are as the eye sees them (0..1 on the screen); ``linear`` turns
them into the light values the shaders work in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

Colour = Tuple[float, float, float]

# Sunset and sunrise: (where the sun is, the band above it, the far side of the sky).
PALETTES = {
    "orange": ((1.00, 0.52, 0.18), (0.96, 0.56, 0.44), (0.46, 0.40, 0.62)),
    "gold": ((1.00, 0.74, 0.28), (1.00, 0.68, 0.42), (0.44, 0.48, 0.68)),
    "crimson": ((1.00, 0.33, 0.16), (0.90, 0.38, 0.38), (0.38, 0.31, 0.56)),
    "pink": ((1.00, 0.50, 0.42), (0.96, 0.50, 0.68), (0.52, 0.40, 0.70)),
    "peach": ((1.00, 0.66, 0.46), (0.92, 0.62, 0.62), (0.50, 0.50, 0.72)),
    "pale": ((0.96, 0.80, 0.60), (0.80, 0.72, 0.74), (0.54, 0.58, 0.72)),
}
GLOW_SHARE = 0.375    # how much of the horizon, all the way round, is on the sun's side


LUMA = np.array([0.2126, 0.7152, 0.0722], dtype="f4")    # how bright each colour looks
# Haze: a thing d metres off is all but gone at 1.7 / density metres (see ``fog_density``).
CLEAR_AIR_FOG = 0.0012    # a clear day: hills fade at about 1.4 km
NIGHT_FOG = 0.0022        # the dark closes in a little
MIST_FOG = 0.0038         # a damp day: about 450 m
RAIN_FOG = (0.0060, 0.0115)   # light rain, about 280 m; a downpour, about 150 m
DUSTY = ("sand", "gravel", "dirt")    # ground whose dust hangs in dry air


def linear(colour) -> np.ndarray:
    return np.asarray(colour, dtype="f4") ** 2.2


def _mix(a, b, k):
    return np.asarray(a, dtype="f4") * (1.0 - k) + np.asarray(b, dtype="f4") * k


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = min(max((x - edge0) / (edge1 - edge0), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


@dataclass
class SkyLook:
    """One day's sky.  Amounts are 0..1 unless said otherwise."""

    palette: str = "orange"
    warm: Colour = PALETTES["orange"][0]
    band: Colour = PALETTES["orange"][1]
    cool: Colour = PALETTES["orange"][2]
    turbidity: float = 0.4        # 0 a crisp deep blue, 1 pale and hazy
    cover: float = 0.3            # how much of the sky is cloud
    cloud_scale: float = 1.0      # small puffs (2) to great banks (0.6)
    cloud_soft: float = 0.22      # hard-edged heaps (0.1) to soft smears (0.4)
    cirrus: float = 0.0           # streaks of high thin cloud
    haze: float = 1.0             # times the usual haze in clear air
    fog_layer: float = 120.0      # m of mist above the eye, when there is mist
    stars: float = 0.4            # none (0) to thousands (1), far from any town
    milky: float = 0.0            # the Milky Way, on the darkest nights
    moon: float = 1.0             # 0 no moon, 0.5 a half, 1 full
    seed: float = 0.0             # which clouds and which stars

    @property
    def day_zenith(self) -> np.ndarray:
        return _mix((0.10, 0.30, 0.78), (0.30, 0.46, 0.80), self.turbidity)

    @property
    def day_horizon(self) -> np.ndarray:
        return _mix((0.60, 0.76, 1.00), (0.84, 0.88, 0.96), self.turbidity)

    def horizon(self, sun_elev: float, glow: float = GLOW_SHARE):
        """The horizon's colour as light, with how much of it is day, twilight and night.

        ``glow`` is 1 looking towards the sun, 0 away from it; left alone it
        gives the average all the way round.  The same sums as the sky shader,
        so that haze fades the land to the sky's own colour.
        """
        day = smoothstep(-0.1, 0.1, sun_elev)
        twilight = smoothstep(0.0, 0.2, 0.2 - abs(sun_elev + 0.1)) * (1.0 - day)
        night = 1.0 - day - twilight
        warm, band, cool = linear(self.warm), linear(self.band), linear(self.cool)
        low = 1.0 - smoothstep(0.0, 0.35, sun_elev)
        low_sun = _mix(_mix(self.day_horizon, band, 0.4), _mix(warm, (1.0, 0.85, 0.6), 0.45), glow)
        day_colour = _mix(self.day_horizon, low_sun, low * 0.8)
        deep = _mix(warm * np.array(DEEPEN, dtype="f4"), warm, smoothstep(-0.2, 0.05, sun_elev))
        tw_colour = _mix(cool, deep, glow) * (0.25 + 0.75 * smoothstep(-0.28, 0.0, sun_elev))
        night_colour = np.array(NIGHT_HORIZON, dtype="f4") * (0.6 + 0.9 * self.moon)
        colour = day_colour * day + tw_colour * twilight + night_colour * night
        return colour.astype("f4"), day, twilight, night


DEEPEN = (1.0, 0.62, 0.45)      # the sunset's colour, redder once the sun is down
NIGHT_HORIZON = (0.010, 0.012, 0.022)


def _tier(rng, tiers):
    """One of ``(weight, low, high)``, then a value in its range."""
    weights = np.array([t[0] for t in tiers], dtype=float)
    _, low, high = tiers[int(rng.choice(len(tiers), p=weights / weights.sum()))]
    return float(rng.uniform(low, high))


def sample_look(rng) -> SkyLook:
    """A sky for a new world."""
    names = list(PALETTES)
    first, second = (names[int(i)] for i in rng.choice(len(names), size=2, replace=False))
    share = float(rng.uniform(0.0, 0.45))
    warm, band, cool = (tuple(float(v) for v in _mix(a, b, share)) for a, b in zip(PALETTES[first], PALETTES[second]))
    stars = _tier(rng, ((0.12, 0.0, 0.04), (0.30, 0.05, 0.30), (0.33, 0.30, 0.70), (0.25, 0.70, 1.0)))
    return SkyLook(
        palette=first, warm=warm, band=band, cool=cool,
        turbidity=float(rng.uniform(0.0, 1.0)),
        cover=_tier(rng, ((0.28, 0.0, 0.12), (0.26, 0.15, 0.35), (0.22, 0.35, 0.55), (0.16, 0.55, 0.75), (0.08, 0.80, 0.95))),
        cloud_scale=float(rng.uniform(0.6, 2.0)),
        cloud_soft=float(rng.uniform(0.10, 0.40)),
        cirrus=0.0 if rng.random() < 0.4 else float(rng.uniform(0.25, 0.95)),
        haze=float(rng.uniform(0.7, 2.2)),
        fog_layer=float(rng.uniform(50.0, 260.0)),
        stars=stars,
        milky=float(np.clip((stars - 0.6) / 0.4, 0.0, 1.0) * rng.uniform(0.5, 1.0)),
        moon=0.0 if rng.random() < 0.15 else float(rng.uniform(0.08, 1.0)),
        seed=float(rng.uniform(0.0, 10.0)),
    )


def fog_density(look: SkyLook, sun_elev: float, rain: float, wet: bool, dusty: bool = False) -> float:
    """How thick the air is: what is left of a thing ``d`` metres off is ``exp(-(density * d) ** 2)``.

    The one sum for what is drawn and for what the driver can make out, so thicker fog
    of any kind goes here.  ``rain`` is how hard it rains (0, not at all).
    """
    if rain > 0.0:
        return RAIN_FOG[0] + (RAIN_FOG[1] - RAIN_FOG[0]) * rain
    if wet:
        return MIST_FOG * (0.6 + 0.4 * look.haze)
    bright = float(np.dot(look.horizon(sun_elev)[0], LUMA))
    density = look.haze * CLEAR_AIR_FOG + (NIGHT_FOG - CLEAR_AIR_FOG) * (1.0 - min(bright / 0.5, 1.0))
    return density + (0.0003 if dusty else 0.0)


def day_phase(rng) -> float:
    """A time of day, as a share of it (0.25 is 6 am, 0.5 noon): mostly daylight, never deep night (11 pm to 4 am)."""
    # Buckets around sunrise, morning, noon, afternoon, evening, late-evening
    buckets = np.array([0.25, 0.35, 0.50, 0.65, 0.75, 0.88], dtype="f4")
    stds = np.array([0.020, 0.035, 0.030, 0.035, 0.030, 0.025], dtype="f4")
    weights = np.array([1.1, 1.2, 1.4, 1.2, 1.0, 0.6], dtype="f4")
    weights /= weights.sum()
    i = int(rng.choice(len(buckets), p=weights))
    t = float(rng.normal(buckets[i], stds[i]))
    # Clip out hard night: ignore 11pm-4am
    t = float(np.clip(t, 4.0 / 24.0, 23.0 / 24.0))
    return t % 1.0


def hour_drawn(seed) -> float:
    """The hour the sky of ``seed`` is drawn at, without drawing it (``RenderContext._sample_sun_state``)."""
    rng = np.random.default_rng(seed)
    rng.random(4)            # the sun's compass bearing and tilt, the cloud, the haze
    return 24.0 * day_phase(rng)


def sun_height(hour: float) -> float:
    """How high the sun stands: 1 overhead, 0 on the horizon (6 am and 6 pm), negative below it."""
    return float(np.sin((hour - 6.0) / 12.0 * np.pi))

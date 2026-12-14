"""The sky: every world gets its own, and haze never swallows the road."""

import math

import numpy as np
import pytest

from src.sim import render
from src.sim.sky import PALETTES, SkyLook, sample_look


class Scene:
    """The renderer's sums for light and haze, without a window."""

    regenerate_sky_for_sun = render.RenderContext.regenerate_sky_for_sun
    _update_fog = render.RenderContext._update_fog

    def __init__(self, look, hour, weather="dry", rain=0.0):
        angle = (hour - 6.0) / 12.0 * math.pi
        self.light_dir = np.array([math.cos(angle), math.sin(angle), 0.0], dtype="f4")
        self.sky_look, self._sky_overcast, self.sky_urban = look, look.cover, 0.2
        self.wetness = 1.0 if weather == "wet" else 0.0
        self.precipitation, self.rain_intensity = ("rain", rain) if rain else ("none", 0.0)
        self.regenerate_sky_for_sun()


LOOKS = [sample_look(np.random.default_rng([k, 5])) for k in range(60)]
HOURS = (0.0, 5.0, 5.6, 6.0, 6.4, 7.0, 9.0, 12.0, 15.0, 17.0, 17.6, 18.0, 18.4, 19.0, 22.0)


def test_the_same_seed_gives_the_same_sky():
    assert sample_look(np.random.default_rng([3, 5])) == sample_look(np.random.default_rng([3, 5]))


def test_skies_vary():
    assert len({look.palette for look in LOOKS}) == len(PALETTES)
    for name, low, high in (("cover", 0.1, 0.8), ("stars", 0.05, 0.8), ("moon", 0.05, 0.8), ("turbidity", 0.15, 0.85)):
        values = [getattr(look, name) for look in LOOKS]
        assert min(values) < low and max(values) > high, name
    assert any(look.cirrus == 0.0 for look in LOOKS) and any(look.cirrus > 0.5 for look in LOOKS)
    assert any(look.milky > 0.5 for look in LOOKS) and any(look.milky == 0.0 for look in LOOKS)


@pytest.mark.parametrize("weather, rain, least_m", (("dry", 0.0, 400.0), ("wet", 0.0, 250.0), ("wet", 1.0, 120.0)))
def test_one_can_always_see_down_the_road(weather, rain, least_m):
    """At no hour does haze hide the road closer than the weather warrants (dawn and dusk least of all)."""
    for look in LOOKS[:20]:
        for hour in HOURS:
            scene = Scene(look, hour, weather, rain)
            assert 1.7 / scene.fog_density >= least_m, (hour, look)


def test_rain_and_mist_are_grey_whatever_the_sunset():
    """Thick weather takes the colour out of the haze: no wall of orange at dusk."""
    for look in LOOKS[:20]:
        for hour in (5.6, 6.0, 18.0, 18.4):
            fog = Scene(look, hour, "wet", 1.0).fog_color
            assert (fog.max() - fog.min()) / max(fog.max(), 1e-6) < 0.25, (hour, look.palette, fog)


def test_haze_is_no_brighter_than_the_hour():
    """Haze is lit by the sky: bright by day, dim at dusk, all but black at night."""
    for look in LOOKS[:20]:
        level = [float(Scene(look, hour, "wet", 1.0).fog_color.mean()) for hour in (12.0, 18.4, 23.0)]
        assert level[0] > 0.4 and level[0] > level[1] > level[2] and level[2] < 0.05


def test_light_is_sane_at_every_hour():
    for look in LOOKS[:20]:
        for hour in HOURS:
            scene = Scene(look, hour)
            assert np.all(scene.light_color >= 0.0) and np.all(scene.light_color <= 1.0)
            # The ground's own share of light: something to see by at night, never blown out by day.
            ground = float(scene.light_color.mean()) * (scene.ambient_k + max(float(scene.light_dir[1]), 0.0))
            assert 0.005 < ground < 1.1, (hour, ground)


def test_a_moonless_night_is_darker_than_a_moonlit_one():
    dark, bright = (Scene(SkyLook(moon=m), 23.0) for m in (0.0, 1.0))
    assert dark.light_color.mean() * dark.ambient_k < bright.light_color.mean() * bright.ambient_k

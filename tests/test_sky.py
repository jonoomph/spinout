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
            for light in (scene.light_color, scene.sky_light, scene.ground_light):
                assert np.all(light >= 0.0) and np.all(light <= render.LIGHT_SCALE), (hour, light)
            # The ground's own share of light: something to see by at night, never blown out by day.
            ground = float((scene.sky_light + scene.light_color * max(float(scene.light_dir[1]), 0.0)).mean())
            assert 0.005 < ground < 1.3, (hour, ground)
            # The ground throws back less than the sky gives.
            assert float(scene.ground_light @ render.LUMA) < float(scene.sky_light @ render.LUMA), hour


def test_the_sky_lights_shade_blue_by_day():
    """In shade the light is the sky's, bluer than the sun's; at night the moon's, blue too."""
    for look in LOOKS[:20]:
        noon = Scene(look, 12.0)
        sky, sun = noon.sky_light / noon.sky_light[1], noon.light_color / noon.light_color[1]
        assert sky[2] > sun[2] and sky[0] < sun[0], look


def test_cloud_softens_shadows():
    """A clear noon's shadows are deep; under cloud more of the light is the sky's and they are soft."""
    clear, cloudy = (Scene(SkyLook(cover=c), 12.0) for c in (0.0, 0.9))
    share = [float(s.sky_light @ render.LUMA) / float((s.sky_light + s.light_color) @ render.LUMA) for s in (clear, cloudy)]
    assert share[0] < 0.2 and share[1] > 2.0 * share[0]


def test_a_moonless_night_is_darker_than_a_moonlit_one():
    dark, bright = (Scene(SkyLook(moon=m), 23.0) for m in (0.0, 1.0))
    assert dark.light_color.mean() * dark.ambient_k < bright.light_color.mean() * bright.ambient_k


def test_sun_glare_only_when_the_sun_is_low_and_in_view():
    """Glare needs a graphics card to count the sun; its own sums are checked here."""
    from src.sim import glare

    class Card:
        """Stands in for the graphics card."""

        wireframe = False
        blend_func = None

        def enable(self, _):
            pass

        disable = enable

    class Part(dict):
        value = None

        def __missing__(self, key):
            self[key] = Part()
            return self[key]

        def render(self, *_):
            pass

    def strength(hour, facing_sun=True, weather="dry", rain=0.0, look=SkyLook(cover=0.1)):
        scene = Scene(look, hour, weather, rain)
        scene.camera_pos = np.zeros(3)
        pass_ = object.__new__(glare.SunGlare)
        pass_.ctx, pass_._seen, pass_._boxes = Card(), {}, (None, None)
        pass_.veil, pass_.veil_vao = Part(), Part()
        ahead = np.array([scene.light_dir[0], 0.0, scene.light_dir[2]], dtype=float)
        ahead = (ahead if facing_sun else -ahead) / np.linalg.norm(ahead)
        from src.sim.utils import compute_mvp
        mvp = compute_mvp(1280, 720, (0, 0, 0), (ahead[2], 0.0, -ahead[0]), ahead, (0, 1, 0), fov_deg=50.0)
        return pass_.draw(scene, mvp, (1280, 720))

    low = strength(17.5)
    assert 0.2 < low <= glare.STRENGTH
    assert strength(17.5, facing_sun=False) == 0.0          # behind the driver
    assert strength(23.0) == 0.0                            # night
    assert strength(17.5, weather="wet", rain=1.0) == 0.0   # no sun through rain
    assert strength(17.5, look=SkyLook(cover=0.95)) < 0.04  # nor through a full deck of cloud


def test_hills_and_buildings_hide_the_sun():
    from types import SimpleNamespace

    from src.sim.glare import _boxes, sun_shows

    sun = np.array([math.cos(0.1), math.sin(0.1), 0.0])      # low in the east
    flat = SimpleNamespace(get_height=lambda x, z, include_features=True: 0.0)
    hill = SimpleNamespace(get_height=lambda x, z, include_features=True: 60.0 if x > 200.0 else 0.0)
    eye = (0.0, 1.5, 0.0)
    assert sun_shows(eye, sun, flat) == 1.0
    assert sun_shows(eye, sun, hill) == 0.0

    def house(x, z, top, rotation=0.3):
        return SimpleNamespace(center=(x, z), rotation=rotation, width=12.0, depth=10.0, top=top)

    assert sun_shows(eye, sun, flat, _boxes([house(40.0, 0.0, 9.0)])) == 0.0       # in the way
    assert sun_shows(eye, sun, flat, _boxes([house(40.0, 0.0, 3.0)])) == 1.0       # too low to hide it
    assert sun_shows(eye, sun, flat, _boxes([house(40.0, 30.0, 9.0)])) == 1.0      # off to one side
    assert sun_shows(eye, sun, flat, _boxes([house(-40.0, 0.0, 9.0)])) == 1.0      # behind

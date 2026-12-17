"""Glossy car paint: a cheap screen-space reflection on the player's car.

The picture drawn so far (everything but the car and the rain) is copied to
a texture, as the ponds do (``water.py``).  Each pixel of paint or glass
mirrors the line of sight about its normal, takes the point some metres
along that ray, and looks it up in the copy.  Where the copy has nothing
(the ray leaves the picture, or points back past the camera) a plain sky
over a dark ground stands in, so the body still shows the horizon line that
makes paint read as glossy.  No depth is marched: one lookup a pixel.

How glossy a car is comes from its name and the world's seed (``gloss``):
some are barely shiny with a soft, dim reflection, some are near mirrors.
The copy's mipmaps give the softness: duller paint reads a smaller level.
``render.render_car_solid`` uses it when given a ``finish``.

Traffic is glossy too (``ACTOR_FRAGMENT``, each vehicle its own amount).
``SPINOUT_CAR_REFLECT=player`` keeps it to the player's car (about half the
cost); ``SPINOUT_CAR_REFLECT=0`` draws every car the old, plain way.
"""

from __future__ import annotations

import os
import zlib
from typing import Dict, Tuple

import numpy as np

from .shaders import with_light
from .shadows import GLSL as SHADOW_GLSL

VERTEX = """
#version 330
in vec3 in_vert;
in vec3 in_normal;
in vec4 in_color;
uniform mat4 mvp;
out vec3 v_pos;
out vec3 v_normal;
out vec4 v_color;
void main() {
    gl_Position = mvp * vec4(in_vert, 1.0);
    v_pos = in_vert;
    v_normal = in_normal;
    v_color = in_color;
}
"""

# The reflection both programs share: ``col`` lit as usual, ``shine`` 0 (none) to 1 (mirror).
REFLECT = """
uniform mat4 mvp;
uniform sampler2D scene;
uniform float has_scene;
uniform vec4 view_rect;       // this view's place in the copied picture: x, y, width, height as shares
uniform float scene_lods;     // mip levels in the copy
uniform vec3 cam_pos;
uniform vec3 light_dir;
uniform vec3 light_color;
uniform float ambient_k;
uniform float wetness;
uniform float fog_density;
uniform vec3 fog_color;

vec3 glossy(vec3 col, vec3 pos, vec3 N, float shine, float is_glass) {
    vec3 V = normalize(cam_pos - pos);
    vec3 L = normalize(light_dir);
    float w = clamp(wetness, 0.0, 1.0);
    vec3 R = reflect(-V, N);
    float spec_pow = mix(12.0, 160.0, shine);
    float spec = pow(max(dot(R, L), 0.0), spec_pow) * mix(0.15, 1.4, shine) * step(0.0, L.y);
    col += spec * light_color * (0.15 + 0.25 * w + 0.6 * shine);

    // Stand-in surroundings: sky above the horizon, the road below it.
    float day = smoothstep(-0.1, 0.15, L.y);
    vec3 zenith = mix(vec3(0.0, 0.0, 0.03), vec3(0.42, 0.56, 0.85) * light_color, day);
    vec3 sky = mix(fog_color, zenith, pow(clamp(R.y, 0.0, 1.0), 0.8));
    vec3 ground = vec3(0.42) * (sky_light + 0.75 * max(L.y, 0.0) * light_color);
    float soft = mix(0.25, 0.03, shine);              // dull paint blurs the horizon
    vec3 env = mix(ground, sky, smoothstep(-soft, soft, R.y));
    // The stand-in is flat, and a flat reflection only washes the paint out: it counts for less.
    float found = 0.0;
    if (has_scene > 0.5) {
        // What the ray meets is taken to be some metres off: near enough for the road,
        // kerbs and cars beside, far enough for houses and trees.
        vec4 clip = mvp * vec4(pos + R * 14.0, 1.0);
        if (clip.w > 0.05) {
            vec2 uv = clip.xy / clip.w * 0.5 + 0.5;
            vec2 edge = smoothstep(0.0, 0.1, uv) * smoothstep(0.0, 0.1, 1.0 - uv);
            // Rays that turn back toward the camera find only the car itself: leave those to the sky.
            float facing = smoothstep(0.0, 0.35, dot(R, -V) + 0.35);
            float lod = (1.0 - shine) * scene_lods * 0.55;
            vec3 seen = pow(textureLod(scene, view_rect.xy + clamp(uv, 0.002, 0.998) * view_rect.zw, lod).rgb,
                            vec3(2.2));
            found = edge.x * edge.y * facing;
            env = mix(env, seen, found);
        }
    }
    // Fresnel: a little head on, much more at a glancing view.
    float f0 = mix(0.02, 0.10, shine);
    float fres = f0 + (1.0 - f0) * pow(1.0 - max(dot(N, V), 0.0), 5.0);
    float amount = clamp(fres * mix(0.35, 1.0, shine) + 0.2 * shine * shine, 0.0, 1.0) * shine;
    // Paint keeps its colour under the clear coat; glass is a darker mirror.
    amount = min(amount * (1.0 + 0.5 * w), mix(0.6, 0.5, is_glass)) * mix(0.55, 1.0, max(found, is_glass));
    return mix(col, env, amount);
}

vec3 fogged(vec3 col, vec3 pos) {
    float dist = length(cam_pos - pos);
    float dens = max(fog_density, 0.0);
    float heightBias = clamp(0.20 * exp(-0.02 * max(pos.y, 0.0)), 0.0, 0.20);
    float dd = dist * (1.0 + heightBias);
    return mix(fog_color, col, clamp(exp(-dens * dens * dd * dd), 0.0, 1.0));
}
"""

FRAGMENT = """
#version 330
in vec3 v_pos;
in vec3 v_normal;
in vec4 v_color;

uniform vec3 paint;           // the body colour, to tell paint from trim
uniform vec3 glass;
uniform float gloss;          // 0 dull .. 1 mirror
uniform vec3  headlight_pos0;
uniform vec3  headlight_pos1;
uniform vec3  headlight_dir;
uniform float headlight_intensity;
uniform float headlight_range;
out vec4 fragColor;
""" + SHADOW_GLSL + REFLECT + """
void main() {
    vec3 N = normalize(v_normal);
    vec3 L = normalize(light_dir);
    float w = clamp(wetness, 0.0, 1.0);

    // The same light as the plain shader, worked per pixel.
    // (A lit lamp's colour comes one over: the light falling on it falls on its own colour, not on
    // that, or a brake lamp, two parts red to one of green and blue, came out pink.)
    vec3 lens = v_color.r > 1.001 ? v_color.rgb - 1.0 : v_color.rgb;
    vec3 albedo = decoded(lens) * mix(1.0, 0.85, w);
    // The car's own shadow on itself is left out: its map is for the ground round it.
    vec3 col = albedo * (sky_lit(N) + 0.75 * max(dot(N, L), 0.0) * world_visible(v_pos, N) * light_color);
    vec3 Hdir = normalize(headlight_dir);
    float hl = 0.0;
    for (int i = 0; i < 2; ++i) {
        vec3 toL = v_pos - ((i == 0) ? headlight_pos0 : headlight_pos1);
        float dl = length(toL);
        if (dl < headlight_range && dl > 0.001) {
            float spot = max(dot(toL / dl, Hdir), 0.0);
            float att = pow(max(0.0, 1.0 - dl / headlight_range), 2.0);
            hl += spot * att * max(abs(dot(N, Hdir)), 0.25);
        }
    }
    col += albedo * (HEADLAMPS * headlight_intensity * hl);

    // Only paint and glass shine; tyres, trim and lamps stay as they were.
    float is_paint = step(distance(v_color.rgb, paint), 0.01);
    float is_glass = step(distance(v_color.rgb, glass), 0.01);
    float shine = max(is_paint * gloss, is_glass * 0.8);
    if (shine > 0.0) col = glossy(col, v_pos, N, shine, is_glass);
    // A lamp that is lit shines by itself: its colour comes one over (see ``carmodel.SIGNAL_LIT``).
    if (v_color.r > 1.001) col = max(col, v_color.rgb - 1.0);
    fragColor = vec4(pow(max(fogged(col, v_pos), 0.0), vec3(1.0 / 2.2)), v_color.a);
}
"""

# For traffic (``traffic/render.py``): its vertex shader has lit the colour already
# and passes the normal and how glossy the part is.
ACTOR_FRAGMENT = """
#version 330
in vec4 color;
in vec3 v_pos;
in vec3 v_normal;
in float v_shine;
out vec4 fragColor;
""" + SHADOW_GLSL + REFLECT + """
void main() {
    vec3 col = color.rgb;
    // Lit in the vertex shader; the sun's share is taken away where it is hidden.
    vec3 n = normalize(v_normal);
    float direct = 0.75 * max(dot(n, normalize(light_dir)), 0.0);
    if (direct > 0.001 && shadow_on > 0.0) {
        vec3 sky = sky_lit(n), sun = direct * light_color;
        col *= (sky + sun * sun_visible(v_pos, n)) / max(sky + sun, vec3(1e-4));
    }
    if (v_shine != 0.0) {
        float is_glass = step(v_shine, 0.0);          // glass comes as a negative shine
        col = glossy(col, v_pos, normalize(v_normal), abs(v_shine), is_glass);
    }
    fragColor = vec4(pow(max(fogged(col, v_pos), 0.0), vec3(1.0 / 2.2)), color.a);
}
"""


def enabled() -> bool:
    """Whether the player's car is glossy (``SPINOUT_CAR_REFLECT=0`` turns it off)."""
    return os.environ.get("SPINOUT_CAR_REFLECT", "all") not in ("0", "off", "no")


def traffic_enabled() -> bool:
    """Whether traffic is glossy too (unless ``SPINOUT_CAR_REFLECT`` is ``player`` or off)."""
    return enabled() and os.environ.get("SPINOUT_CAR_REFLECT", "all") != "player"


def gloss(name: str, seed=None) -> float:
    """How glossy a car's paint is, 0 dull to 1 mirror: the same each time for a name and seed.

    About a third are only lightly glossy, about a quarter near mirrors.
    """
    key = f"{name}|{seed}".encode()
    u = (zlib.crc32(key) & 0xFFFFFF) / float(0xFFFFFF)
    return float(0.12 + 0.86 * u ** 1.4)


class CarPaint:
    """The program for glossy paint and the copy of the picture it reflects."""

    def __init__(self, ctx) -> None:
        self.ctx = ctx
        self.program = ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        self._copies: Dict[Tuple[int, int], tuple] = {}

    def capture(self, programs=None) -> bool:
        """Copy the picture so far into the texture ``programs`` read (the car's own if none); False if it cannot."""
        import moderngl

        ctx = self.ctx
        programs = programs or [self.program]
        target = ctx.fbo
        try:
            size = tuple(int(v) for v in target.size)
            held = self._copies.get(size)
            if held is None:
                if len(self._copies) >= 4:
                    self._release_copies()
                texture = ctx.texture(size, 3)
                texture.repeat_x = texture.repeat_y = False
                held = self._copies[size] = (texture, ctx.framebuffer(color_attachments=[texture]))
            texture, fbo = held
            ctx.copy_framebuffer(fbo, target)
            target.use()
            texture.build_mipmaps()
            texture.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            x, y, w, h = ctx.viewport
            texture.use(6)
            for program in programs:
                program["view_rect"].value = (x / size[0], y / size[1], w / size[0], h / size[1])
                program["scene_lods"].value = float(np.floor(np.log2(max(size))))
                program["scene"].value = 6
                program["has_scene"].value = 1.0
            return True
        except Exception:
            target.use()
            for program in programs:
                program["has_scene"].value = 0.0
            return False

    def set_car(self, paint, glass, shine: float) -> None:
        program = self.program
        program["paint"].value = tuple(float(c) for c in paint[:3])
        program["glass"].value = tuple(float(c) for c in glass[:3])
        program["gloss"].value = float(shine)

    def _release_copies(self) -> None:
        for texture, fbo in self._copies.values():
            fbo.release()
            texture.release()
        self._copies.clear()

    def release(self) -> None:
        self._release_copies()
        self.program.release()


FRAGMENT, ACTOR_FRAGMENT = with_light(FRAGMENT), with_light(ACTOR_FRAGMENT)

__all__ = ["ACTOR_FRAGMENT", "CarPaint", "enabled", "gloss", "traffic_enabled"]

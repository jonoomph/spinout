"""Shadows from the sun: one depth picture of the world as the sun sees it.

Each frame, everything that casts a shadow (buildings, street furniture and
trees, plants, traffic and people, the car) is drawn once more, depth only,
from the sun's direction into a square map over the ground round the camera
(about 200 m across, more of it ahead than behind).  The ground, roads and
whatever else asks then look up whether the sun can see them: four taps of
the map, which the graphics card compares and blends, so edges are soft.

Only the sun's own light is taken away: the light of the sky stays, so
shadows are deep at noon under a clear sky, faint under cloud, and gone
once the sun is down (at night everything is lit by the sky alone).

``SPINOUT_SHADOWS=0`` draws without them.
"""

from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np

SIZE = 2048            # texels a side
REACH = 100.0          # m from the middle of the map to its edge
AHEAD = 45.0           # m the middle of the map is ahead of the camera
DISTANCE = 300.0       # m from the middle back towards the sun, where the map is taken from
DEPTH = 600.0          # m of depth it holds
UNIT = 7               # texture unit the map is read from

# What every shader that receives shadows includes: ``sun_visible(p, n)`` is
# 1 where the sun reaches ``p`` (on a surface facing ``n``), 0 where it is hidden.
GLSL = """
uniform sampler2DShadow shadow_map;
uniform mat4 shadow_vp;
uniform float shadow_on;      // 0 none .. 1 full

float sun_visible(vec3 p, vec3 n) {
    if (shadow_on <= 0.0) return 1.0;
    vec4 c = shadow_vp * vec4(p + n * 0.06, 1.0);
    vec3 q = c.xyz * 0.5 + 0.5;
    if (q.x <= 0.0 || q.y <= 0.0 || q.x >= 1.0 || q.y >= 1.0 || q.z >= 1.0) return 1.0;
    float border = min(min(q.x, q.y), min(1.0 - q.x, 1.0 - q.y));
    float z = q.z - 0.00025;
    vec2 t = vec2(0.5 / 2048.0);
    float seen = 0.25 * (texture(shadow_map, vec3(q.xy + vec2(-t.x, -t.y), z))
                       + texture(shadow_map, vec3(q.xy + vec2( t.x, -t.y), z))
                       + texture(shadow_map, vec3(q.xy + vec2(-t.x,  t.y), z))
                       + texture(shadow_map, vec3(q.xy + vec2( t.x,  t.y), z)));
    return mix(1.0, seen, shadow_on * smoothstep(0.0, 0.06, border));
}
"""


def enabled() -> bool:
    return os.environ.get("SPINOUT_SHADOWS", "1") not in ("0", "off", "no")


def strength(light_dir) -> float:
    """How much shadow the sun gives at its height: none below 3 degrees, full from 7."""
    up = float(light_dir[1]) / max(float(np.linalg.norm(light_dir)), 1e-9)
    t = min(max((up - 0.05) / 0.07, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def light_matrix(light_dir, cam_pos, forward) -> np.ndarray:
    """The sun's view of the ground round the camera: ``clip = matrix @ (x, y, z, 1)``.

    The middle is kept on whole texels as the camera moves, so shadow edges
    stay still instead of crawling.
    """
    sun = np.asarray(light_dir, dtype=float)
    sun = sun / max(np.linalg.norm(sun), 1e-9)
    flat = np.array([float(forward[0]), 0.0, float(forward[2])])
    flat = flat / max(np.linalg.norm(flat), 1e-9)
    centre = np.asarray(cam_pos, dtype=float) + AHEAD * flat
    up = np.array([0.0, 1.0, 0.0]) if abs(sun[1]) < 0.99 else np.array([0.0, 0.0, 1.0])
    x = np.cross(up, sun)
    x /= np.linalg.norm(x)
    y = np.cross(sun, x)
    texel = 2.0 * REACH / SIZE
    cx, cy = math.floor(float(centre @ x) / texel) * texel, math.floor(float(centre @ y) / texel) * texel
    centre = centre + (cx - float(centre @ x)) * x + (cy - float(centre @ y)) * y
    eye = centre + DISTANCE * sun
    view = np.eye(4)
    view[0, :3], view[1, :3], view[2, :3] = x, y, sun
    view[:3, 3] = -view[:3, :3] @ eye
    near, far = 0.1, DEPTH
    proj = np.diag([1.0 / REACH, 1.0 / REACH, -2.0 / (far - near), 1.0])
    proj[2, 3] = -(far + near) / (far - near)
    return (proj @ view).astype("f4")


class SunShadows:
    """The depth map and the frame buffer it is drawn into."""

    def __init__(self, ctx) -> None:
        import moderngl

        self.ctx = ctx
        self.map = ctx.depth_texture((SIZE, SIZE))
        self.map.compare_func = "<="                      # read as lit / hidden, blended between texels
        self.map.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.map.repeat_x = self.map.repeat_y = False
        self.fbo = ctx.framebuffer(depth_attachment=self.map)
        self.matrix: Optional[np.ndarray] = None
        self.on = 0.0

    def draw(self, light_dir, cam_pos, forward, casters) -> None:
        """Draw ``casters(matrix)`` into the map, as the sun sees them; nothing if the sun is too low."""
        self.on = strength(light_dir) if enabled() else 0.0
        self.matrix = light_matrix(light_dir, cam_pos, forward)
        ctx = self.ctx
        if self.on <= 0.0:
            return
        before, viewport = ctx.fbo, ctx.viewport
        offset, wire = ctx.polygon_offset, ctx.wireframe
        try:
            self.fbo.use()
            ctx.viewport = (0, 0, SIZE, SIZE)
            self.fbo.clear(depth=1.0)
            ctx.wireframe = False
            ctx.polygon_offset = (2.0, 4.0)                 # the steeper a face, the further it is pushed back
            casters(self.matrix)
        finally:
            ctx.polygon_offset = offset
            ctx.wireframe = wire
            before.use()
            ctx.viewport = viewport

    def bind(self) -> None:
        self.map.use(UNIT)

    def release(self) -> None:
        self.fbo.release()
        self.map.release()


__all__ = ["GLSL", "SunShadows", "UNIT", "enabled", "light_matrix", "strength"]

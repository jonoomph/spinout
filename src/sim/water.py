"""Ponds in the low ground, and the water drawn on them.

A pond is put where the ground is already low, away from every road and
building, and a shallow bowl is dug there so the water has somewhere to lie:
nothing that was there is flooded.  The water is one flat fan of triangles
per pond.  Its reflection is taken from the picture already drawn: each
point of water looks up the picture where its mirrored line of sight would
land, so sky, hills, trees and houses show in it at the cost of one copy of
the screen and one texture read per pixel of water.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

ROAD_CLEAR = 16.0          # m between a pond's bank and the edge of any road
BUILDING_CLEAR = 12.0
EDGE_CLEAR = 10.0
BANK = 1.5                 # the bank is shaped out to this many radii
FREEBOARD = 0.35           # m the rim stands above the water
SEGMENTS = 28


@dataclass
class Pond:
    """One pond: ``outline`` is its rim as ``(n, 2)`` map points, ``level`` the water's height."""

    x: float
    z: float
    radius: float
    level: float
    depth: float
    outline: np.ndarray

    def contains(self, x: float, z: float, margin: float = 0.0) -> bool:
        return math.hypot(x - self.x, z - self.z) < self.radius * 1.25 + margin


def _shape(rng, radius: float):
    """A rim that is not a circle: ``r(angle)``."""
    a, b = rng.uniform(0.0, 2.0 * math.pi, 2)
    wide, lobes = float(rng.uniform(0.08, 0.28)), float(rng.uniform(0.04, 0.14))
    return lambda t: radius * (1.0 + wide * np.sin(2.0 * t + a) + lobes * np.sin(3.0 * t + b))


def dig_ponds(terrain, built, buildings: Optional[dict], rng, most: Optional[int] = None) -> List[Pond]:
    """Find low ground clear of everything, dig ponds there and return them.

    Changes ``terrain.heights`` inside each pond's bank and nowhere else.  A
    town gets none.
    """
    from scipy.ndimage import gaussian_filter, uniform_filter
    from scipy.spatial import cKDTree

    if built.network.template == "town":
        return []
    heights = terrain.heights
    cx, cz = terrain.cell_size_x, terrain.cell_size_z
    width, depth_m = terrain.width, terrain.height
    if most is None:
        most = int(rng.choice([0, 1, 2, 3, 4], p=[0.12, 0.3, 0.3, 0.18, 0.1]))
        most = min(most + int(width * depth_m / 400000.0), 5)
    if most <= 0:
        return []
    # How far below its surroundings each spot lies.
    smooth = gaussian_filter(heights, 2.0)
    low = smooth - uniform_filter(smooth, size=max(5, int(90.0 / cx)))
    centres = np.vstack([b.centers[::2] for b in built.edges.values()])
    reach = np.concatenate([np.full(len(b.centers[::2]), b.edge.spec.half_width + b.edge.spec.sidewalk + ROAD_CLEAR)
                            for b in built.edges.values()])
    roads = cKDTree(centres)
    instances = (buildings or {}).get("instances") or []
    homes = np.array([i.center for i in instances], dtype=float).reshape(-1, 2)
    home_size = np.array([0.5 * math.hypot(i.width, i.depth) + BUILDING_CLEAR for i in instances])

    def height_at(x, z):
        fx, fz = np.clip(x / cx, 0.0, terrain.res_x - 1.001), np.clip(z / cz, 0.0, terrain.res_z - 1.001)
        ix, iz = fx.astype(int), fz.astype(int)
        tx, tz = fx - ix, fz - iz
        return ((1 - tx) * (1 - tz) * heights[ix, iz] + tx * (1 - tz) * heights[ix + 1, iz]
                + (1 - tx) * tz * heights[ix, iz + 1] + tx * tz * heights[ix + 1, iz + 1])

    order = np.argsort(low, axis=None)
    order = order[: max(200, len(order) // 6)]           # the lowest sixth of the map
    order = order[rng.permutation(len(order))[:600]]
    order = order[np.argsort(low.ravel()[order])]
    ponds: List[Pond] = []
    angles = np.linspace(0.0, 2.0 * math.pi, SEGMENTS, endpoint=False)
    for flat in order:
        if len(ponds) >= most:
            break
        ix, iz = np.unravel_index(int(flat), heights.shape)
        x, z = ix * cx, iz * cz
        for radius in (float(rng.uniform(14.0, 30.0)), float(rng.uniform(8.0, 14.0))):
            far = radius * BANK * 1.3
            if not (far + EDGE_CLEAR < x < width - far - EDGE_CLEAR and far + EDGE_CLEAR < z < depth_m - far - EDGE_CLEAR):
                continue
            dist, idx = roads.query((x, z), k=min(8, len(centres)))
            if np.any(dist < reach[idx] + far):
                continue
            if len(homes) and np.any(np.hypot(homes[:, 0] - x, homes[:, 1] - z) < home_size + far):
                continue
            if any(math.hypot(p.x - x, p.z - z) < (p.radius + radius) * BANK * 1.3 + 25.0 for p in ponds):
                continue
            rim_r = _shape(rng, radius)
            r = rim_r(angles)
            rim = height_at(x + r * np.cos(angles), z + r * np.sin(angles))
            # Not on a hillside: the bank would be a cliff on one side.
            if float(rim.max() - rim.min()) > 0.11 * radius + 0.5:
                continue
            level = float(rim.min()) - FREEBOARD
            deep = float(rng.uniform(0.7, 1.6)) * min(1.0, radius / 14.0)
            # Dig: a bowl inside the rim, and a bank easing back to the ground beyond it.
            span_x, span_z = int(far / cx) + 2, int(far / cz) + 2
            i0, i1 = max(ix - span_x, 0), min(ix + span_x + 1, terrain.res_x)
            j0, j1 = max(iz - span_z, 0), min(iz + span_z + 1, terrain.res_z)
            gx, gz = np.meshgrid(np.arange(i0, i1) * cx - x, np.arange(j0, j1) * cz - z, indexing="ij")
            t = np.hypot(gx, gz) / np.maximum(rim_r(np.arctan2(gz, gx)), 1e-6)
            patch = heights[i0:i1, j0:j1]
            bowl = level + FREEBOARD - (deep + FREEBOARD) * np.clip(1.0 - t * t, 0.0, 1.0)
            ease = np.clip((t - 1.0) / (BANK - 1.0), 0.0, 1.0)
            ease = ease * ease * (3.0 - 2.0 * ease)
            # The rim is level all the way round: cut into the slope above, banked up below,
            # so the water's edge is always where it meets the ground and never open air.
            bank = (level + FREEBOARD) * (1.0 - ease) + patch * ease
            hollow = np.minimum(patch, bowl)
            lip = np.clip((t - 0.7) / 0.2, 0.0, 1.0)
            shaped = np.where(t < 1.0, hollow + (bowl - hollow) * lip * lip * (3.0 - 2.0 * lip), bank)
            heights[i0:i1, j0:j1] = shaped
            outline = np.column_stack([x + r * np.cos(angles), z + r * np.sin(angles)])
            ponds.append(Pond(float(x), float(z), radius, level, deep, outline))
            break
    return ponds


def pond_vertices(ponds: List[Pond]) -> np.ndarray:
    """The water of every pond as ``x y z depth`` triangles (``depth``: 1 in the middle, 0 at the rim)."""
    out = []
    for p in ponds:
        centre = (p.x, p.level, p.z, 1.0)
        ring = [(float(q[0]), p.level, float(q[1]), 0.0) for q in p.outline]
        # Two rings, so the depth shading is round and not a star.
        mid = [(p.x + 0.55 * (q[0] - p.x), p.level, p.z + 0.55 * (q[2] - p.z), 0.7) for q in ring]
        n = len(ring)
        for k in range(n):
            a, b, c, d = mid[k], mid[(k + 1) % n], ring[k], ring[(k + 1) % n]
            out += [centre, a, b, a, c, d, a, d, b]
    return np.asarray(out, dtype="f4").reshape(-1, 4)


VERTEX = """
#version 330
in vec3 in_vert;
in float in_depth;
uniform mat4 mvp;
out vec3 v_world;
out float v_depth;
void main() {
    gl_Position = mvp * vec4(in_vert, 1.0);
    v_world = in_vert;
    v_depth = in_depth;
}
"""

FRAGMENT = """
#version 330
in vec3 v_world;
in float v_depth;
uniform sampler2D scene;
uniform float has_scene;
uniform vec4 view_rect;       // where this view lies in the copied picture: x, y, width, height as shares
uniform mat4 mvp;
uniform vec3 cam_pos;
uniform vec3 light_dir;
uniform vec3 light_color;
uniform float ambient_k;
uniform float fog_density;
uniform vec3 fog_color;
uniform float time;
uniform float rain;
uniform vec2 wind;
out vec4 fragColor;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
// The slope of the ripples: two sets crossing, drifting with the wind.
vec2 ripples(vec2 p) {
    vec2 d = wind * time * 0.35;
    float e = 0.07;
    vec2 a = p * 0.9 + d, b = p * 2.3 - d * 0.7 + 11.0;
    float h = noise(a) + 0.5 * noise(b);
    float hx = noise(a + vec2(e, 0.0)) + 0.5 * noise(b + vec2(e, 0.0));
    float hz = noise(a + vec2(0.0, e)) + 0.5 * noise(b + vec2(0.0, e));
    return vec2(hx - h, hz - h) / e;
}

void main() {
    float dist = length(cam_pos - v_world);
    vec3 V = (cam_pos - v_world) / max(dist, 1e-4);
    // Ripples flatten with distance, where they would only sparkle, and stiffen in rain.
    float rough = (0.022 + 0.05 * rain) * clamp(40.0 / dist, 0.15, 1.0) * clamp(V.y * 5.0, 0.2, 1.0);
    vec2 slope = ripples(v_world.xz) * rough;
    vec3 N = normalize(vec3(-slope.x, 1.0, -slope.y));
    vec3 R = reflect(-V, N);
    R.y = abs(R.y);

    // Sky to fall back on where the picture has nothing to offer.
    vec3 sky = fog_color * (0.75 + 0.5 * R.y);

    // Look the mirrored line of sight up in the picture already drawn.
    vec3 mirror = sky;
    if (has_scene > 0.5) {
        // What is mirrored is taken to be some way off: right for the far bank and the
        // sky, and near enough for trees and houses round the pond.
        vec4 clip = mvp * vec4(v_world + R * 70.0, 1.0);
        if (clip.w > 0.0) {
            vec2 uv = clip.xy / clip.w * 0.5 + 0.5;
            // Fade to sky at the edges of the picture, where there is nothing beyond.
            vec2 edge = smoothstep(0.0, 0.08, uv) * smoothstep(0.0, 0.08, 1.0 - uv);
            vec3 seen = pow(texture(scene, view_rect.xy + clamp(uv, 0.002, 0.998) * view_rect.zw).rgb, vec3(2.2));
            mirror = mix(sky, seen, edge.x * edge.y);
        }
    }

    // The water itself: dark, greener and murkier where it is deep.
    vec3 body = mix(vec3(0.10, 0.13, 0.10), vec3(0.03, 0.07, 0.08), smoothstep(0.0, 0.8, v_depth));
    body *= (ambient_k + 0.35 + 0.4 * max(light_dir.y, 0.0)) * light_color;
    // Looking along the water it is a mirror; looking down into it, less so.
    float fresnel = 0.04 + 0.96 * pow(1.0 - max(dot(V, N), 0.0), 5.0);
    fresnel = clamp(fresnel * 1.25 + 0.12, 0.0, 1.0);
    vec3 col = mix(body, mirror * 0.92, fresnel);
    // The sun's glitter.
    vec3 H = normalize(normalize(light_dir) + V);
    col += light_color * pow(max(dot(N, H), 0.0), 220.0) * 1.6 * step(0.0, light_dir.y);

    float dens = max(fog_density * (0.5 + 0.5 * ambient_k), 0.0);
    col = mix(fog_color, col, clamp(exp(-pow(dens * dist, 2.0)), 0.0, 1.0));
    // Thin at the very edge, so the bank shows through the shallows.
    float alpha = mix(0.55, 1.0, smoothstep(0.0, 0.25, v_depth));
    fragColor = vec4(pow(max(col, 0.0), vec3(1.0 / 2.2)), max(alpha, fresnel));
}
"""


class WaterRenderer:
    """Every pond in one buffer, and the copy of the picture they reflect."""

    def __init__(self, ctx, ponds: List[Pond]) -> None:
        self.ctx = ctx
        self.ponds = list(ponds)
        self.program = ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        data = pond_vertices(self.ponds)
        self.triangles = len(data) // 3
        self._vbo = ctx.buffer(data.tobytes())
        self._vao = ctx.vertex_array(self.program, [(self._vbo, "3f 1f", "in_vert", "in_depth")])
        self._copies: Dict[Tuple[int, int], tuple] = {}
        self._at = np.array([[p.x, p.level, p.z, p.radius] for p in self.ponds], dtype=float).reshape(-1, 4)

    def in_view(self, cam_pos, forward, reach: float = 700.0) -> bool:
        """Whether any pond could be in the picture (near enough, and not behind the camera)."""
        if not len(self._at):
            return False
        to = self._at[:, :3] - np.asarray(cam_pos, dtype=float)
        dist = np.linalg.norm(to, axis=1)
        return bool(np.any((dist < reach) & (to @ np.asarray(forward, dtype=float) > -self._at[:, 3] * 1.3)))

    def _copy(self, target, size: Tuple[int, int]):
        """The picture so far, as a texture."""
        import moderngl

        held = self._copies.get(size)
        if held is None:
            if len(self._copies) >= 4:               # views of odd sizes come and go
                for texture, fbo in self._copies.values():
                    fbo.release()
                    texture.release()
                self._copies.clear()
            texture = self.ctx.texture(size, 3)
            texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
            texture.repeat_x = texture.repeat_y = False
            held = self._copies[size] = (texture, self.ctx.framebuffer(color_attachments=[texture]))
        self.ctx.copy_framebuffer(held[1], target)
        target.use()
        return held[0]

    def draw(self, mvp, scene, size: Tuple[int, int], time: float, reflect: bool = True) -> None:
        import moderngl

        ctx, program = self.ctx, self.program
        target = ctx.fbo
        texture = None
        if reflect:
            try:
                full = tuple(int(v) for v in target.size)
                texture = self._copy(target, full)
                x, y, w, h = ctx.viewport
                program["view_rect"].value = (x / full[0], y / full[1], w / full[0], h / full[1])
            except Exception:
                texture = None                      # no copy to be had: plain sky in the water
                target.use()
        program["mvp"].write(np.asarray(mvp, dtype="f4").T.tobytes())
        scene._apply_common_uniforms(program)
        program["time"].value = float(time)
        program["rain"].value = float(getattr(scene, "rain_intensity", 0.0))
        wind = getattr(scene, "cloud_wind", (1.0, 0.35))
        program["wind"].value = (float(wind[0]), float(wind[1]))
        program["has_scene"].value = 1.0 if texture is not None else 0.0
        if texture is not None:
            texture.use(5)
            program["scene"].value = 5
        was_wire = ctx.wireframe
        ctx.wireframe = False
        ctx.enable(moderngl.BLEND)
        try:
            self._vao.render(moderngl.TRIANGLES)
        finally:
            ctx.wireframe = was_wire

    def release(self) -> None:
        for texture, fbo in self._copies.values():
            fbo.release()
            texture.release()
        self._copies.clear()
        for item in (self._vao, self._vbo, self.program):
            item.release()


__all__ = ["Pond", "WaterRenderer", "dig_ponds", "pond_vertices"]

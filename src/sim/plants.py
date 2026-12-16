"""Bushes, hedges and flower beds round houses: a few shapes, drawn many times.

Four shapes of a few dozen triangles each.  Every plant is one of them at its
own size and turn, its own green and (some of them) its own flowers; the
vertex shader also pushes each plant's lumps in and out differently, so no
two have the same outline.  Leaves and flowers are speckle drawn by the
fragment shader, so they cost no triangles.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

INSTANCE_FORMAT = "3f 1f 3f 3f 3f 2f /i"
INSTANCE_NAMES = ("i_pos", "i_yaw", "i_scale", "i_leaf", "i_flower", "i_style")
INSTANCE_FLOATS = 15
SHAPES = ("bush", "hedge", "cone", "bed")

GREENS = ["2f5a2a", "3a6b2f", "27502b", "44702e", "355f3a", "4f7a35", "2b4a2a", "5a7d3a", "3f6a4a", "63803a"]
AUTUMN = ["7d6a2a", "6e4428", "86602a", "5e5a2c"]
FLOWERS = ["e8e2d8", "d94a6a", "e05a3a", "f0c030", "b060c8", "6a7ae0", "f08ab0", "f4f0e0", "c8283a", "f0a040", "9a4ad0"]


def _lathe(profile: Sequence, sides: int) -> np.ndarray:
    """Triangles of a shape turned about the y axis: ``profile`` is ``(radius, height)`` up it."""
    ring = [(math.cos(2.0 * math.pi * k / sides), math.sin(2.0 * math.pi * k / sides)) for k in range(sides)]
    tris: List[tuple] = []
    for (r0, y0), (r1, y1) in zip(profile, profile[1:]):
        for (c0, s0), (c1, s1) in zip(ring, ring[1:] + ring[:1]):
            a, b = (r0 * c0, y0, r0 * s0), (r0 * c1, y0, r0 * s1)
            c, d = (r1 * c1, y1, r1 * s1), (r1 * c0, y1, r1 * s0)
            if r0 > 1e-6:
                tris += [a, b, c]
            if r1 > 1e-6:
                tris += [a, c, d]
    return np.asarray(tris, dtype="f4")


def make_shapes() -> Dict[str, np.ndarray]:
    """Unit plants: about 1 m across and 1 m tall, standing on y = 0 (a little below, for slopes)."""
    box = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    hedge: List[tuple] = []
    # A hedge: upright sides drawn in a little at the top, and a top.
    low, high, inset = -0.25, 1.0, 0.82
    for (ax, az), (bx, bz) in zip(box, np.roll(box, -1, axis=0)):
        hedge += [(ax, low, az), (bx, low, bz), (bx * inset, high, bz * inset),
                  (ax, low, az), (bx * inset, high, bz * inset), (ax * inset, high, az * inset)]
    top = box * inset
    hedge += [(top[0, 0], high, top[0, 1]), (top[1, 0], high, top[1, 1]), (top[2, 0], high, top[2, 1]),
              (top[0, 0], high, top[0, 1]), (top[2, 0], high, top[2, 1]), (top[3, 0], high, top[3, 1])]
    return {
        "bush": _lathe([(0.44, -0.25), (0.5, 0.3), (0.34, 0.82), (0.0, 1.0)], 6),
        "hedge": np.asarray(hedge, dtype="f4"),
        "cone": _lathe([(0.42, -0.25), (0.46, 0.15), (0.0, 1.0)], 6),
        "bed": _lathe([(0.5, -0.2), (0.48, 0.45), (0.0, 1.0)], 6),
    }


VERTEX = """
#version 330
in vec3 in_vert;
in vec3 i_pos;
in float i_yaw;
in vec3 i_scale;
in vec3 i_leaf;
in vec3 i_flower;
in vec2 i_style;      // how much of it is in flower, its own number
uniform mat4 mvp;
uniform vec3 cam_pos;
out vec3 v_world;
out vec3 v_local;
out float dist;
flat out vec3 v_leaf;
flat out vec3 v_flower;
flat out vec2 v_style;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }

void main() {
    // Each plant's lumps stand in and out their own way.
    float lump = hash(in_vert.xz * 7.3 + in_vert.y * 3.1 + i_style.y);
    vec3 p = in_vert * i_scale;
    p.xz *= 0.82 + 0.36 * lump;
    p.y *= 0.9 + 0.2 * hash(in_vert.zx * 5.1 + i_style.y * 1.7) * step(0.3, in_vert.y);
    float c = cos(i_yaw), s = sin(i_yaw);
    vec3 world = i_pos + vec3(p.x * c + p.z * s, p.y, -p.x * s + p.z * c);
    gl_Position = mvp * vec4(world, 1.0);
    v_world = world;
    v_local = p;
    dist = length(world - cam_pos);
    v_leaf = i_leaf; v_flower = i_flower; v_style = i_style;
}
"""

FRAGMENT = """
#version 330
in vec3 v_world;
in vec3 v_local;
in float dist;
flat in vec3 v_leaf;
flat in vec3 v_flower;
flat in vec2 v_style;
uniform vec3 cam_pos;
uniform vec3 light_dir;
uniform vec3 light_color;
uniform float ambient_k;
uniform float fog_density;
uniform vec3 fog_color;
uniform float wetness;
uniform vec3  headlight_pos0;
uniform vec3  headlight_pos1;
uniform vec3  headlight_dir;
uniform float headlight_intensity;
uniform float headlight_range;
out vec4 fragColor;

float hash3(vec3 p) { return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453); }

void main() {
    // Speckle fades out where it would only shimmer.
    float px = max(fwidth(v_local.x), max(fwidth(v_local.y), fwidth(v_local.z)));
    float detail = clamp(1.4 - px * 14.0, 0.0, 1.0);
    vec3 cell = floor(v_local * 9.0 + v_style.y);
    float leaf = hash3(cell);
    vec3 albedo = v_leaf * mix(1.0, 0.62 + 0.76 * leaf, detail);
    // Flowers: bright specks, more of them towards the light at the top.
    float bloom = hash3(floor(v_local * 13.0) + 31.0 + v_style.y);
    float share = v_style.x * (0.55 + 0.45 * smoothstep(0.0, 0.5, v_local.y));
    float flower = step(1.0 - share, bloom);
    albedo = mix(albedo, v_flower * (0.85 + 0.3 * leaf), mix(share * 0.8, flower, detail));
    // Darker low down and inside, where leaves shade each other.
    albedo *= 0.62 + 0.38 * smoothstep(-0.1, 0.7, v_local.y);

    vec3 N = normalize(cross(dFdx(v_world), dFdy(v_world)));
    vec3 V = normalize(cam_pos - v_world);
    if (dot(N, V) < 0.0) N = -N;
    vec3 L = normalize(light_dir);
    albedo *= mix(1.0, 0.85, clamp(wetness, 0.0, 1.0));
    // Leaves let light through: a softer fall-off than a wall's, but a crown still has a dark side.
    float sun = 0.8 * max((dot(N, L) + 0.35) / 1.35, 0.0) * sun_visible(v_world, N);
    vec3 col = albedo * (sky_lit(N) + sun * light_color);
    if (headlight_intensity > 0.0 && dist < headlight_range * 1.2) {
        vec3 Hd = normalize(headlight_dir);
        float hl = 0.0;
        for (int i = 0; i < 2; ++i) {
            vec3 to = v_world - (i == 0 ? headlight_pos0 : headlight_pos1);
            float d = length(to);
            if (d < headlight_range && d > 0.001) {
                float fall = 1.0 - d / headlight_range;
                hl += max(dot(to / d, Hd), 0.0) * fall * fall * 0.6;
            }
        }
        col += albedo * headlight_intensity * hl;
    }
    float dens = max(fog_density, 0.0);
    float far = dist * (1.0 + clamp(0.20 * exp(-0.02 * max(v_world.y, 0.0)), 0.0, 0.20));
    col = mix(fog_color, col, clamp(exp(-pow(dens * far, 2.0)), 0.0, 1.0));
    fragColor = vec4(pow(max(col, 0.0), vec3(1.0 / 2.2)), 1.0);
}
"""


def _rgb(hex_colour: str) -> np.ndarray:
    return (np.array([int(hex_colour[i:i + 2], 16) for i in (0, 2, 4)], dtype=float) / 255.0) ** 2.2


def random_plant(rng, shape: Optional[str] = None, autumn: float = 0.0) -> Dict[str, object]:
    """One plant's shape, size and finish; ``autumn`` is the share that have turned."""
    shape = shape or str(rng.choice(SHAPES, p=[0.46, 0.14, 0.2, 0.2]))
    if shape == "bush":
        w = float(rng.uniform(0.8, 2.2))
        size = (w, float(rng.uniform(0.6, 1.5)) * (0.6 + 0.3 * w), w * float(rng.uniform(0.8, 1.25)))
    elif shape == "hedge":
        size = (float(rng.uniform(2.0, 5.5)), float(rng.uniform(0.7, 1.6)), float(rng.uniform(0.6, 1.0)))
    elif shape == "cone":
        w = float(rng.uniform(0.7, 1.4))
        size = (w, float(rng.uniform(1.4, 3.2)), w)
    else:
        w = float(rng.uniform(0.9, 2.4))
        size = (w, float(rng.uniform(0.3, 0.6)), w * float(rng.uniform(0.6, 1.4)))
    leaf = _rgb(GREENS[int(rng.integers(len(GREENS)))])
    if shape != "cone" and rng.random() < 0.6 * autumn:
        leaf = _rgb(AUTUMN[int(rng.integers(len(AUTUMN)))])
    leaf = np.clip(leaf * rng.uniform(0.8, 1.2) + rng.normal(0.0, 0.01, 3), 0.01, 1.0)
    in_flower = {"bush": 0.35, "hedge": 0.12, "cone": 0.0, "bed": 0.95}[shape]
    amount = float(rng.uniform(0.08, 0.3) if shape != "bed" else rng.uniform(0.3, 0.6)) if rng.random() < in_flower else 0.0
    flower = _rgb(FLOWERS[int(rng.integers(len(FLOWERS)))])
    return {"shape": shape, "size": size, "leaf": tuple(leaf), "flower": tuple(flower), "amount": amount,
            "seed": float(rng.uniform(0.0, 50.0)), "yaw": float(rng.uniform(0.0, 2.0 * math.pi))}


def row(plant: Dict[str, object], x: float, y: float, z: float, yaw: Optional[float] = None) -> List[float]:
    return [x, y, z, plant["yaw"] if yaw is None else yaw, *plant["size"], *plant["leaf"], *plant["flower"],
            plant["amount"], plant["seed"]]


def plant_buildings(terrain, buildings, rng, clear: Optional[Callable[[float, float], bool]] = None,
                    town: bool = False, autumn: float = 0.0) -> Dict[str, np.ndarray]:
    """Plants round the homes among ``buildings``: ``{shape: (n, 15) instance rows}``.

    Against the walls either side of the door and down the sides, loose in
    the yard, and now and then a hedge along the front.  ``clear(x, z)`` says
    whether a spot is free (off the road and its paving, out of the water).
    """
    out: Dict[str, List[List[float]]] = {name: [] for name in SHAPES}
    homes = {"house": 1.0, "farmhouse": 1.0, "shack": 0.35, "small": 0.5, "apartment": 0.6, "barn": 0.15, "store": 0.0}

    def inside_any(x: float, z: float, own) -> bool:
        for b in buildings:
            if b is own or (b.center[0] - x) ** 2 + (b.center[1] - z) ** 2 > (0.75 * (b.width + b.depth)) ** 2:
                continue
            c, s = math.cos(b.rotation), math.sin(b.rotation)
            dx, dz = x - b.center[0], z - b.center[1]
            if abs(dx * c - dz * s) < 0.5 * b.width + 0.6 and abs(dx * s + dz * c) < 0.5 * b.depth + 0.6:
                return True
        return False

    def put(b, lx: float, lz: float, plant, yaw: Optional[float] = None) -> None:
        c, s = math.cos(b.rotation), math.sin(b.rotation)
        x, z = b.center[0] + lx * c + lz * s, b.center[1] - lx * s + lz * c
        if not (2.0 < x < terrain.width - 2.0 and 2.0 < z < terrain.height - 2.0):
            return
        if (clear is not None and not clear(x, z)) or inside_any(x, z, b):
            return
        y = float(terrain._height_from_grid(x, z))
        if np.isfinite(y):
            out[plant["shape"]].append(row(plant, x, y, z, yaw))

    for b in buildings:
        keen = homes.get(b.kind, 0.0)
        if keen <= 0.0 or rng.random() > keen * 0.85:
            continue
        hw, hd = 0.5 * b.width, 0.5 * b.depth
        tidy = rng.random() < 0.6                     # a kept garden, or whatever came up
        # Against the front wall, either side of the door (not in a town, where the paving runs up to it).
        if not town:
            for side in (-1.0, 1.0):
                x = 1.4 + float(rng.uniform(0.0, 0.6))
                kind = str(rng.choice(["bush", "cone", "bed"])) if tidy else None
                while x < hw - 0.3 and rng.random() < 0.8:
                    plant = random_plant(rng, kind if tidy and rng.random() < 0.8 else None, autumn)
                    if plant["shape"] == "hedge":
                        plant = random_plant(rng, "bush", autumn)
                    out_by = hd + 0.5 * plant["size"][2] + 0.15 + (getattr(b, "porch", 0.0) + 0.3 if getattr(b, "porch", 0.0) else 0.0)
                    put(b, b.door * b.width + side * (x + 0.5 * plant["size"][0]), out_by, plant)
                    x += plant["size"][0] + float(rng.uniform(0.1, 1.2))
        # Down the sides and along the back.
        for side in (-1.0, 1.0):
            for _ in range(int(rng.integers(0, 4))):
                plant = random_plant(rng, None, autumn)
                if plant["shape"] == "hedge":
                    put(b, side * (hw + 0.5 * plant["size"][2] + 0.2), float(rng.uniform(-hd * 0.6, hd * 0.6)), plant,
                        b.rotation + 0.5 * math.pi)
                else:
                    put(b, side * (hw + 0.5 * plant["size"][0] + 0.2), float(rng.uniform(-hd, hd)), plant)
        for _ in range(int(rng.integers(0, 3))):
            plant = random_plant(rng, None, autumn)
            put(b, float(rng.uniform(-hw, hw)), -hd - 0.5 * plant["size"][2] - 0.2, plant,
                b.rotation if plant["shape"] == "hedge" else None)
        # Loose in the yard.
        for _ in range(int(rng.integers(0, 2 if town else 6))):
            plant = random_plant(rng, str(rng.choice(["bush", "bush", "cone", "bed"])), autumn)
            angle, reach = float(rng.uniform(0.0, 2.0 * math.pi)), float(rng.uniform(2.5, 11.0))
            put(b, (hw + reach) * math.cos(angle), (hd + reach) * math.sin(angle), plant)
        # A hedge across the front of the yard.
        if not town and b.kind in ("house", "farmhouse") and rng.random() < 0.22:
            plant = random_plant(rng, "hedge", autumn)
            run, x = float(rng.uniform(4.0, 7.0)), -hw - 1.0
            while x < hw + 1.0:
                piece = dict(plant, size=(float(rng.uniform(2.5, 4.0)), plant["size"][1], plant["size"][2]),
                             seed=float(rng.uniform(0.0, 50.0)))
                if abs(x + 0.5 * piece["size"][0] - b.door * b.width) > 0.5 * piece["size"][0] + 0.9:      # a gap at the path
                    put(b, x + 0.5 * piece["size"][0], hd + run, piece, b.rotation)
                x += piece["size"][0] - 0.1
    return {name: np.asarray(rows, dtype="f4").reshape(-1, INSTANCE_FLOATS) for name, rows in out.items()}


class PlantRenderer:
    """The shapes on the graphics card and every plant drawn from them."""

    def __init__(self, ctx, plants: Dict[str, np.ndarray]) -> None:
        self.ctx = ctx
        from .shaders import with_light
        from .shadows import GLSL as SHADOW_GLSL

        self.program = ctx.program(
            vertex_shader=VERTEX,
            fragment_shader=with_light(FRAGMENT.replace("out vec4 fragColor;\n", "out vec4 fragColor;\n" + SHADOW_GLSL, 1)))
        self._items: list = []
        self._draws: list = []
        self.count = self.triangles = 0
        shapes = make_shapes()
        for name, rows in plants.items():
            rows = np.asarray(rows, dtype="f4").reshape(-1, INSTANCE_FLOATS)
            if not len(rows):
                continue
            vbo, inst = ctx.buffer(shapes[name].tobytes()), ctx.buffer(np.ascontiguousarray(rows).tobytes())
            vao = ctx.vertex_array(self.program, [(vbo, "3f", "in_vert"), (inst, INSTANCE_FORMAT, *INSTANCE_NAMES)])
            self._items += [vbo, inst, vao]
            self._draws.append((vao, len(rows)))
            self.count += len(rows)
            self.triangles += len(rows) * len(shapes[name]) // 3

    def draw(self, mvp: np.ndarray) -> None:
        import moderngl

        if not self._draws:
            return
        self.program["mvp"].write(np.asarray(mvp, dtype="f4").T.tobytes())
        for vao, count in self._draws:
            vao.render(moderngl.TRIANGLES, instances=count)

    def release(self) -> None:
        for item in self._items:
            item.release()
        self.program.release()
        self._items, self._draws = [], []


__all__ = ["PlantRenderer", "SHAPES", "make_shapes", "plant_buildings", "random_plant", "row"]

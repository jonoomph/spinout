"""Water on the road: a shine all over it, and puddles where it stands.

Drawn over the pavement once everything else is in the picture, and lit by
that picture: looking along the road, water is a mirror, of a white sky, of
the cars and houses beyond it and of every lamp; looking down into it, it is
only dark.  Puddles lie where a pattern fixed to the ground puts them, on the
level, more of them the harder it rains, with rings where drops fall in.
On a trail (``roads/trails.py``) the water lies in the wheel tracks only, and
stands there more readily: they are the low ground.  On a road under snow
(``roads/snow.py``) it is wet wherever the snow is thin or worn through, slush
in the tracks shining even on a dry day, and the snow itself stays dry.  Ice is
glass, a mirror all over, whatever the weather.

Only plain GLSL 3.30 with every input given, so that it comes out the same on
any maker's card.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

BOXES = 20                  # things near enough to find their own reflection, the car first
BOX_REACH = 130.0           # m
SLUSH_WET = 0.6             # how wet slush on a snowy road is, even when it is not raining

VERTEX = """
#version 330
in vec3 in_vert;
in float in_cover;
uniform mat4 mvp;
out vec3 v_pos;
out float v_cover;
void main() {
    gl_Position = mvp * vec4(in_vert, 1.0);
    v_pos = in_vert;
    v_cover = in_cover;
}
"""

FRAGMENT = """
#version 330
#define BOXES %d
in vec3 v_pos;
in float v_cover;             // a trail's tracks: how much of the ground they cover (2 and over: worn ground)
uniform int tracks;           // 1 when drawn on a trail's tracks, 2 on snow, 3 on ice, 0 on pavement, 4 on its holes
uniform mat4 mvp;
uniform sampler2D scene;      // the picture so far
uniform vec4 view_rect;       // this view's place in it: x, y, width, height as shares
uniform vec2 scene_size;
uniform vec3 cam_pos;
uniform vec3 light_dir;
uniform vec3 light_color;
uniform float fog_density;
uniform vec3 fog_color;
uniform float wetness;
uniform float rain_strength;
uniform float time;
uniform int box_count;
uniform vec4 box_at[BOXES];   // x, y (its foot), z, height
uniform vec4 box_turn[BOXES]; // sin and cos of its heading, half its length, half its width
out vec4 fragColor;

float hash(vec2 p) {
    vec3 q = fract(vec3(p.xyx) * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
               mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
}
vec3 decode(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }

// The slope of the water where drops fall: a ring spreading from a place of its own in each cell.
vec2 rings(vec2 p, float cell, float shift) {
    vec2 q = p / cell + shift, i = floor(q), slope = vec2(0.0);
    for (int x = -1; x <= 1; ++x) for (int y = -1; y <= 1; ++y) {
        vec2 c = i + vec2(float(x), float(y));
        float clock = time * 1.5 + hash(c + 7.1) * 9.0;
        float turn = floor(clock), age = clock - turn;
        if (hash(c + turn * 1.7) > 0.25 + 0.65 * rain_strength) continue;
        vec2 at = c + 0.2 + 0.6 * vec2(hash(c + turn * 3.1), hash(c - turn * 2.3));
        vec2 to = q - at;
        float far = length(to), off = (far - age * 0.85) * 11.0;
        if (far > 1e-3 && abs(off) < 3.14159)
            slope += to / far * sin(off) * (0.5 + 0.5 * cos(off)) * (1.0 - age);
    }
    return slope;
}

// The sky, where the picture has nothing to show of it.
vec3 sky(vec3 R) {
    float clear = 1.0 - clamp(fog_density * 160.0, 0.0, 1.0);
    return fog_color * mix(vec3(1.0), vec3(0.62, 0.76, 1.0), clear * smoothstep(0.05, 0.6, R.y));
}

// How far along the ray from ``p`` the first of the boxes is (the far distance if none).
float reach(vec3 p, vec3 R, float far) {
    float nearest = far;
    for (int k = 0; k < box_count && k < BOXES; ++k) {
        vec3 d = p - box_at[k].xyz;
        vec4 b = box_turn[k];
        vec3 o = vec3(d.x * b.x + d.z * b.y, d.y - 0.5 * box_at[k].w, d.x * b.y - d.z * b.x);
        vec3 w = vec3(R.x * b.x + R.z * b.y, R.y, R.x * b.y - R.z * b.x);
        w += vec3(1e-5) * (step(vec3(0.0), w) * 2.0 - 1.0);
        vec3 h = vec3(b.z, 0.5 * box_at[k].w, b.w);
        vec3 one = (-h - o) / w, two = (h - o) / w;
        vec3 lo = min(one, two), hi = max(one, two);
        float enters = max(max(lo.x, lo.y), lo.z), leaves = min(min(hi.x, hi.y), hi.z);
        if (leaves > enters && enters > 0.05 && enters < nearest) nearest = enters;
    }
    return nearest;
}

vec3 mirrored(vec3 R, float far, float lod) {
    vec3 open = sky(R);
    vec4 clip = mvp * vec4(v_pos + R * far, 1.0);
    if (clip.w < 0.05) return open;
    vec2 uv = clip.xy / clip.w * 0.5 + 0.5;
    vec2 edge = smoothstep(vec2(0.0), vec2(0.07), uv) * smoothstep(vec2(0.0), vec2(0.07), 1.0 - uv);
    vec3 seen = decode(textureLod(scene, view_rect.xy + clamp(uv, 0.003, 0.997) * view_rect.zw, lod).rgb);
    return mix(open, seen, edge.x * edge.y);
}

void main() {
    // On a trail only the tracks hold water, and not their frayed edges.
    float cover = 1.0;
    if (tracks == 1) {
        if (v_cover >= 1.5) discard;
        cover = smoothstep(0.45, 0.9, v_cover);
        if (cover < 0.01) discard;
    } else if (tracks == 2) {
        // Snow (alpha 2 and over) is wet where it is thin; the clumps of slush on it are not drawn.
        if (v_cover < 1.5) discard;
        cover = 1.0 - smoothstep(0.2, 0.55, v_cover - 2.0);
        if (cover < 0.01) discard;
    } else if (tracks == 3) {
        cover = smoothstep(0.3, 0.7, v_cover - 2.0);
        if (cover < 0.01) discard;
    }
    vec2 P = v_pos.xz;
    float px = max(length(fwidth(P)), 1e-4);
    vec3 across = dFdx(v_pos), along = dFdy(v_pos);
    vec3 under = decode(textureLod(scene, gl_FragCoord.xy / scene_size, 0.0).rgb);
    vec3 face = cross(across, along);
    float level = abs(face.y) / max(length(face), 1e-12);
    float dist = length(cam_pos - v_pos);
    vec3 V = (cam_pos - v_pos) / max(dist, 1e-4);
    float wet = clamp(wetness + 0.45 * rain_strength, 0.0, 1.0);

    // Where water stands: hollows metres across with ragged shores, on the level.
    float hollow = 0.40 * noise(P * 0.16 + 3.7) + 0.42 * noise(P * 0.36 - 8.2) + 0.18 * noise(P * 1.3 + 1.9);
    hollow += 0.035 * (mix(noise(P * 7.0), 0.5, clamp(px * 7.0, 0.0, 1.0)) - 0.5);
    // (Not in a hole in the road: water fills it to the brim, walls and all, where a puddle lies.)
    float steep = tracks == 4 ? 0.0 : sqrt(max(1.0 - level * level, 0.0)) / max(level, 1e-3);
    float shore = mix(0.69, 0.59, clamp(rain_strength, 0.0, 1.0)) + 0.25 * smoothstep(0.05, 0.13, steep);
    shore -= 0.09 * float(tracks == 1 || tracks == 2 || tracks == 3);
    float soft = 0.012 + 0.02 * clamp(px * 2.0, 0.0, 1.0);
    float pool = smoothstep(shore - soft, shore + soft, hollow) * wet;
    // Damp round the shore: darker, and shinier than the rest.
    float damp = smoothstep(shore - 0.09, shore, hollow) * wet;
    bool ice = tracks == 3;
    if (ice) { pool = 1.0; damp = 1.0; wet = 1.0; }

    // The surface: rings in the pools, the grain of the asphalt in the film of water elsewhere.
    float close = clamp(1.0 - px * 9.0, 0.0, 1.0);
    vec2 slope = vec2(0.0);
    if (!ice && pool > 0.01 && rain_strength > 0.01 && close > 0.0)
        slope = (rings(P, 0.34, 0.0) + rings(P, 0.55, 17.3)) * 0.055 * close;
    float flow = ice ? 0.0 : time;    // ice holds still
    slope += (vec2(noise(P * 0.9 + flow * 0.5), noise(P * 0.9 + 31.0 - flow * 0.4)) - 0.5) * 0.006;
    // Ice is glass that froze unevenly: rippled a little, and dulled with frost in patches.
    float frost = 0.0;
    if (ice) {
        slope += (vec2(noise(P * 2.3 + 4.0), noise(P * 2.3 - 9.0)) - 0.5) * 0.05 * close;
        frost = smoothstep(0.45, 0.8, 0.6 * noise(P * 0.5 + 2.0) + 0.4 * noise(P * 3.1 - 5.0));
    }
    vec3 N = normalize(vec3(-slope.x, 1.0, -slope.y));
    vec3 R = reflect(-V, N);
    R = normalize(vec3(R.x, max(abs(R.y), 0.004), R.z));
    float look = clamp(dot(N, V), 0.0, 1.0);
    float glance = pow(1.0 - look, 5.0);
    float open = max(60.0, 3.0 * dist);
    float far = pool > 0.0 ? reach(v_pos, R, open) : open;

    // A pool is a mirror; the film blurs what it shows, drawn out towards whoever is looking.
    vec3 pooled = mirrored(R, far, ice ? 1.5 + 2.0 * frost : 0.0);
    vec3 sheen = vec3(0.0);
    for (int k = 0; k < 3; ++k) {
        vec3 T = normalize(R + vec3(0.0, 0.05 + 0.13 * float(k) + 0.02, 0.0));
        sheen += mirrored(T, open, 3.0 + 0.6 * float(k)) * (0.46 - 0.13 * float(k));
    }
    float patchy = 0.55 + 0.45 * noise(P * 0.22 + 5.0);
    float film = (0.015 + 0.62 * glance) * wet * mix(patchy, 1.15, damp);
    float mirror = (0.03 + 0.97 * pow(1.0 - look, 4.2)) * (ice ? 0.85 - 0.55 * frost : 1.0);

    // Water darkens what it lies on.
    vec3 ground = under * mix(1.0, mix(0.80, 0.60, damp), wet);
    ground *= mix(1.0, 0.72, pool);
    vec3 col = mix(mix(ground, sheen, film), mix(ground, pooled, mirror), pool);

    // The sun in it, low and ahead, when there is one to see.
    vec3 L = normalize(light_dir);
    vec3 H = normalize(L + V);
    float facing = max(dot(N, H), 0.0);
    float sun = step(0.0, L.y) * (1.0 - clamp(rain_strength * 3.0, 0.0, 1.0)) * (1.0 - clamp(fog_density * 200.0, 0.0, 1.0));
    float bounce = 0.03 + 0.97 * pow(1.0 - max(dot(V, H), 0.0), 5.0);
    col += light_color * sun * bounce * mix(wet * 2.2 * pow(facing, 60.0), 14.0 * pow(facing, 900.0), pool);

    // The air between has already been painted over the road: it hides this as much.
    float air = exp(-pow(max(fog_density, 0.0) * dist, 2.0));
    col = mix(under, col, air * cover);
    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}
""" % BOXES


def standing(env, eye: np.ndarray, with_car: bool) -> np.ndarray:
    """What stands near ``eye``, nearest first, as ``(n, 8)``: x, foot, z, height, sin, cos, half length, half width."""
    from .traffic.collide import _ACTOR_HEIGHT

    rows: List[np.ndarray] = []
    if env.traffic is not None:
        b = env.traffic.boxes()
        if len(b["x"]):
            tall = np.array([_ACTOR_HEIGHT[int(k)] for k in b["klass"]], dtype=float)
            rows.append(np.column_stack([b["x"], b["y"], b["z"], tall, np.sin(b["yaw"]), np.cos(b["yaw"]),
                                         b["half_len"], b["half_wid"]]))
    obstacles = getattr(env, "obstacles", None)
    if obstacles is not None and len(obstacles.box):
        o = obstacles.box
        rows.append(np.column_stack([o[:, 0], o[:, 5], o[:, 1], o[:, 6] - o[:, 5], np.sin(o[:, 2]), np.cos(o[:, 2]),
                                     o[:, 3], o[:, 4]]))
    near = np.concatenate(rows) if rows else np.zeros((0, 8))
    if len(near):
        apart = np.hypot(near[:, 0] - eye[0], near[:, 2] - eye[2]) - np.hypot(near[:, 6], near[:, 7])
        order = np.argsort(apart, kind="stable")
        near = near[order[apart[order] < BOX_REACH]]
    if with_car and env.car is not None:
        at, _, yaw, length, width, height = env._ego_box()
        foot = at[1] - float(env.car.cg_height_m)
        near = np.vstack([[at[0], foot, at[2], height, np.sin(yaw), np.cos(yaw), 0.5 * length, 0.5 * width], near])
    return near[:BOXES]


class WetRoad:
    """The program, the copy of the picture it mirrors, and the pavement it is drawn on."""

    def __init__(self, ctx) -> None:
        self.ctx = ctx
        self.program = ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        self._copies: Dict[Tuple[int, int], tuple] = {}
        self._roads: Dict[int, tuple] = {}

    def _copy(self, target, size: Tuple[int, int]):
        import moderngl

        held = self._copies.get(size)
        if held is None:
            if len(self._copies) >= 4:               # views of odd sizes come and go
                self._let_go(self._copies)
            texture = self.ctx.texture(size, 3)
            texture.repeat_x = texture.repeat_y = False
            held = self._copies[size] = (texture, self.ctx.framebuffer(color_attachments=[texture]))
        texture, fbo = held
        self.ctx.copy_framebuffer(fbo, target)
        target.use()
        texture.build_mipmaps()
        texture.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        return texture

    def _on(self, vbo, layout: str):
        """The pavement in ``vbo``, as this program reads it."""
        held = self._roads.get(id(vbo))
        if held is None or held[0] is not vbo:
            if len(self._roads) >= 4:
                self._roads.clear()
            held = self._roads[id(vbo)] = (vbo, self.ctx.vertex_array(self.program, [(vbo, layout, "in_vert", "in_cover")]))
        return held[1]

    def draw(self, env, mvp, scene, with_car: bool) -> None:
        import moderngl

        wet = min(float(scene.wetness) + 0.45 * float(scene.rain_intensity), 1.0)
        # Under snow, the road where the snow is thin: slush is wet whatever the weather.
        # On a trail, its tracks in place of the deck (which there is the ground), and not its bumps.
        snow = env.road_layers.get("snow")
        tracks = env.road_layers.get("treads")
        if snow:
            roads = [(snow, "3f 12x f", 2)]
            ice = env.road_layers.get("ice")
            if ice:
                roads.append((ice, "3f 12x f", 3))
            wet = max(wet, SLUSH_WET)
        elif tracks:
            roads = [(tracks, "3f 12x f", 1)]
        else:
            roads = [(env.road_layers.get("deck"), "3f 12x f", 0), (env.road_layers.get("relief"), "3f 12x f 12x", 4)]
        if wet <= 0.02 or not any(layer for layer, _, _ in roads):
            return
        ctx, program = self.ctx, self.program
        target = ctx.fbo
        size = tuple(int(v) for v in target.size)
        try:
            texture = self._copy(target, size)
        except Exception:                            # no copy to be had: the road stays as it is
            target.use()
            return
        x, y, w, h = ctx.viewport
        program["view_rect"].value = (x / size[0], y / size[1], w / size[0], h / size[1])
        program["scene_size"].value = (float(size[0]), float(size[1]))
        program["mvp"].write(np.asarray(mvp, dtype="f4").T.tobytes())
        scene._apply_common_uniforms(program)
        if program["wetness"].value < wet - 0.45 * float(scene.rain_intensity):
            program["wetness"].value = wet - 0.45 * float(scene.rain_intensity)
        program["time"].value = float(scene._rain_time) % 3600.0
        texture.use(5)
        program["scene"].value = 5
        boxes = np.zeros((BOXES, 8), dtype="f4")
        near = standing(env, np.asarray(scene.camera_pos, dtype=float), with_car)
        boxes[:len(near)] = near
        program["box_count"].value = len(near)
        program["box_at"].write(boxes[:, :4].tobytes())
        program["box_turn"].write(boxes[:, 4:].tobytes())
        was_wire, offset = ctx.wireframe, ctx.polygon_offset
        ctx.wireframe = False
        ctx.polygon_offset = (-4.0, -8.0)            # over the paint, the topmost of the road's layers
        target.depth_mask = False
        ctx.disable(moderngl.BLEND)
        try:
            for layer, layout, on_tracks in roads:
                if layer:
                    program["tracks"].value = on_tracks
                    self._on(layer[1], layout).render(moderngl.TRIANGLES)
        finally:
            ctx.enable(moderngl.BLEND)
            target.depth_mask = True
            ctx.polygon_offset = offset
            ctx.wireframe = was_wire

    @staticmethod
    def _let_go(copies) -> None:
        for texture, fbo in copies.values():
            fbo.release()
            texture.release()
        copies.clear()


__all__ = ["BOXES", "WetRoad", "standing"]

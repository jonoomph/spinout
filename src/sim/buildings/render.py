"""Drawing buildings: a few meshes, each drawn many times, finished by the shader.

The vertex shader stretches a model to one building's size and stands it in
the world; the fragment shader paints the face from where on it a pixel is:
the wall's material, the windows and doors that fit a wall of that size, the
roof.  See ``models.py`` for why.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from ..shaders import with_light
from ..shadows import GLSL as SHADOW_GLSL
from .models import BLANK, Building, BuildingModel, FLAT, ROOF, VERTEX_FLOATS

VERTEX_FORMAT = "3f 3f 4f 4f 2f"
VERTEX_NAMES = ("in_vert", "in_fixed", "in_uv", "in_face", "in_info")
INSTANCE_FORMAT = "3f 1f 3f 3f 3f 3f 3f 4f 4f 3f /i"
INSTANCE_NAMES = ("i_pos", "i_yaw", "i_scale", "i_wall", "i_trim", "i_roof", "i_accent", "i_style", "i_win", "i_misc")
INSTANCE_FLOATS = 30

VERTEX = """
#version 330
in vec3 in_vert;      // shares of the building's width, height and depth
in vec3 in_fixed;     // metres on top of that
in vec4 in_uv;        // u = x * s + y, v = z * height + w
in vec4 in_face;      // the face's width and height, the same way
in vec2 in_info;      // which of width (0) or depth (1) s is; the part

in vec3 i_pos;
in float i_yaw;
in vec3 i_scale;      // width, height, depth
in vec3 i_wall;
in vec3 i_trim;
in vec3 i_roof;
in vec3 i_accent;
in vec4 i_style;      // wall material, roof material, age, seed
in vec4 i_win;        // bay, window width, window height, floor height
in vec3 i_misc;       // ground floor height, window kind, door

uniform mat4 mvp;
uniform vec3 cam_pos;

out vec3 v_world;
out vec3 v_local;
out vec2 v_uv;
out float dist;
flat out vec2 v_face;
flat out float v_part;
flat out vec3 v_wall;
flat out vec3 v_trim;
flat out vec3 v_roof;
flat out vec3 v_accent;
flat out vec4 v_style;
flat out vec4 v_win;
flat out vec3 v_misc;

void main() {
    vec3 p = in_vert * i_scale + in_fixed;
    float c = cos(i_yaw), s = sin(i_yaw);
    vec3 world = i_pos + vec3(p.x * c + p.z * s, p.y, -p.x * s + p.z * c);
    gl_Position = mvp * vec4(world, 1.0);
    float along = in_info.x < 0.5 ? i_scale.x : i_scale.z;
    v_uv = vec2(in_uv.x * along + in_uv.y, in_uv.z * i_scale.y + in_uv.w);
    v_face = vec2(in_face.x * along + in_face.y, in_face.z * i_scale.y + in_face.w);
    v_world = world;
    v_local = p;
    dist = length(world - cam_pos);
    v_part = in_info.y;
    v_wall = i_wall; v_trim = i_trim; v_roof = i_roof; v_accent = i_accent;
    v_style = i_style; v_win = i_win; v_misc = i_misc;
}
"""

FRAGMENT = """
#version 330
in vec3 v_world;
in vec3 v_local;
in vec2 v_uv;
in float dist;
flat in vec2 v_face;
flat in float v_part;
flat in vec3 v_wall;
flat in vec3 v_trim;
flat in vec3 v_roof;
flat in vec3 v_accent;
flat in vec4 v_style;
flat in vec4 v_win;
flat in vec3 v_misc;

uniform vec3 cam_pos;
uniform vec3 light_dir;
uniform vec3 light_color;
uniform float ambient_k;
uniform float fog_density;
uniform vec3 fog_color;
uniform float wetness;
uniform float lamps_on;       // 0 by day, 1 at night: windows light up
uniform vec3  headlight_pos0;
uniform vec3  headlight_pos1;
uniform vec3  headlight_dir;
uniform float headlight_intensity;
uniform float headlight_range;

out vec4 fragColor;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }

// 1 inside [a, b], softened by the width of a pixel.
float band(float x, float a, float b, float px) {
    return smoothstep(a - px, a + px, x) * (1.0 - smoothstep(b - px, b + px, x));
}

vec3 wall_colour(vec2 uv, float material, float detail, vec2 px) {
    vec3 base = v_wall;
    int m = int(material + 0.5);
    if (m == 1 || m == 7) {                       // brick, stone
        vec2 size = m == 1 ? vec2(0.26, 0.085) : vec2(0.62, 0.3);
        float row = floor(uv.y / size.y);
        vec2 b = vec2(uv.x / size.x + 0.5 * mod(row, 2.0), uv.y / size.y);
        vec2 f = fract(b);
        float joint = 1.0 - band(f.x, 0.05, 0.97, px.x / size.x) * band(f.y, 0.1, 0.95, px.y / size.y);
        vec3 brick = base * (0.82 + 0.36 * hash(floor(b) + v_style.w));
        vec3 near = mix(brick, base * 1.25 + 0.12, joint * 0.75);
        return mix(base * 1.02, near, detail);
    }
    if (m == 2) {                                 // boards laid along the wall
        float f = fract(uv.y / 0.19);
        return base * (1.0 - detail * (0.32 * smoothstep(0.8, 1.0, f) + 0.06 * f));
    }
    if (m == 3) {                                 // boards stood on end
        float n = uv.x / 0.24;
        float f = fract(n);
        float tone = 0.84 + 0.3 * hash(vec2(floor(n), v_style.w));
        return base * mix(1.0, tone * (1.0 - 0.45 * (1.0 - band(f, 0.06, 0.94, px.x / 0.24))), detail);
    }
    if (m == 4) {                                 // ribbed metal sheet
        float rib = 0.5 + 0.5 * sin(uv.x * 31.4);
        float sheet = floor(uv.x / 1.1);
        float tone = 0.9 + 0.18 * hash(vec2(sheet, v_style.w));
        float seam = 1.0 - band(fract(uv.x / 1.1), 0.02, 0.98, px.x / 1.1);
        return base * mix(1.0, tone * (0.86 + 0.2 * rib) * (1.0 - 0.3 * seam), detail);
    }
    if (m == 5) {                                 // cast panels
        vec2 size = vec2(max(v_win.x, 1.0) * 2.0, v_win.w);
        vec2 f = fract(uv / size);
        float joint = 1.0 - band(f.x, 0.012, 0.988, px.x / size.x) * band(f.y, 0.02, 0.98, px.y / size.y);
        float tone = 0.94 + 0.1 * hash(floor(uv / size) + v_style.w);
        return base * mix(1.0, tone * (1.0 - 0.3 * joint), detail);
    }
    // plaster
    float blotch = sin(uv.x * 0.9 + v_style.w) * sin(uv.y * 1.3 + 2.0 * v_style.w);
    return base * (1.0 + 0.05 * blotch * detail);
}

vec3 roof_colour(vec2 at, float along, float material, float detail, vec2 px) {
    vec3 base = v_roof;
    int m = int(material + 0.5);
    if (m == 0 || m == 3) {                       // shingles, tiles: courses up the slope
        float size = m == 0 ? 0.22 : 0.3;
        float row = floor(at.y / size);
        float n = along / (size * 1.6) + 0.5 * mod(row, 2.0);
        float f = fract(at.y / size);
        float tone = 0.8 + 0.4 * hash(vec2(floor(n), row) + v_style.w);
        return base * mix(1.0, tone * (0.75 + 0.25 * f), detail);
    }
    if (m == 1) {                                 // metal with standing seams
        float f = fract(along / 0.45);
        float seam = 1.0 - band(f, 0.08, 0.92, px.x / 0.45);
        float tone = 0.93 + 0.12 * hash(vec2(floor(along / 0.45), v_style.w));
        return base * mix(1.0, tone * (1.0 - 0.3 * seam) + 0.1 * seam, detail);
    }
    float speck = hash(floor(v_local.xz * 6.0));  // gravel
    return base * (1.0 + (0.24 * speck - 0.12) * detail);
}

// The sky and street as a pane shows them: darker low down, a sheen up top.
vec3 glass(vec2 cell, float up, float lit_seed) {
    float tone = hash(cell + v_style.w * 3.1);
    vec3 pane = mix(vec3(0.045, 0.06, 0.08), vec3(0.16, 0.22, 0.28), up * 0.75 + 0.1) * (0.7 + 0.6 * tone);
    float daylight = 0.22 * dot(light_color, vec3(0.333));     // 0 at night, about 0.18 at noon
    pane += 0.35 * fog_color * up * up * (0.3 + daylight * 4.0) * 0.5;
    if (tone > 0.72) pane = mix(pane, vec3(0.55, 0.52, 0.45) * (0.4 + 2.5 * daylight), 0.55);   // a blind drawn
    float on = step(hash(cell * 1.7 + lit_seed), 0.38) * lamps_on;
    vec3 lamp = mix(vec3(1.0, 0.74, 0.36), vec3(0.85, 0.9, 1.0), step(0.8, hash(cell + 9.0)));
    return pane + on * lamp * (0.55 + 0.4 * tone);
}

void main() {
    int part = int(v_part + 0.5);
    vec2 uv = v_uv;
    vec2 px = fwidth(uv);
    float W = v_face.x, H = v_face.y;
    // Fine pattern fades out where it would only shimmer.
    float detail = clamp(1.3 - max(px.x, px.y) * 9.0, 0.0, 1.0);
    float age = v_style.z;
    vec3 albedo;
    vec3 glow = vec3(0.0);
    float shine = 0.0;

    if (part == 4) {
        albedo = roof_colour(v_local.xy, uv.x, v_style.y, detail, px);
        albedo *= 1.0 - 0.3 * age * hash(floor(vec2(uv.x * 0.7, v_local.y * 1.5)) + v_style.w);
    } else if (part == 5) {
        albedo = roof_colour(v_local.xy, uv.x, 2.0, detail, px);
    } else if (part == 6) {
        albedo = v_trim;
    } else if (part == 7) {                       // awning: stripes
        float stripe = step(0.5, fract(uv.x / 0.7 + 0.25));
        albedo = mix(v_accent, mix(v_accent, vec3(0.9), 0.75), stripe * step(0.5, fract(v_style.w * 0.5)));
    } else if (part == 8) {                       // chimney
        albedo = vec3(0.30, 0.13, 0.10) * (0.8 + 0.4 * hash(floor(vec2(uv.x / 0.26, uv.y / 0.085))) * detail);
    } else if (part == 9) {
        albedo = vec3(0.42, 0.44, 0.45) * (1.0 - 0.25 * band(fract(uv.y / 0.25), 0.5, 1.0, px.y / 0.25) * detail);
    } else {
        // ---- a wall -------------------------------------------------------
        float material = v_style.x;
        bool curtain = material > 5.5 && material < 6.5;
        float ground = (part == 13) ? v_win.w : v_misc.x;
        float fh = v_win.w;
        float row = uv.y < ground ? 0.0 : 1.0 + floor((uv.y - ground) / fh);
        float row_y = row < 0.5 ? 0.0 : ground + (row - 1.0) * fh;
        float row_h = row < 0.5 ? ground : fh;
        float y = uv.y - row_y;
        bool whole = row_y + row_h <= H + 0.05;                  // a storey the wall has all of
        float cols = max(1.0, floor((W - 0.6) / v_win.x));
        float cw = W / cols;
        float col = clamp(floor(uv.x / cw), 0.0, cols - 1.0);
        float x = uv.x - (col + 0.5) * cw;
        vec2 cell = vec2(col, row) + floor(v_local.xz * 0.37 + 0.5) * 13.0;
        vec3 bare = wall_colour(uv, curtain ? 5.0 : material, detail, px);
        albedo = bare;
        float kind = v_misc.y;
        float ww = min(v_win.y, cw - 0.5), wh = min(v_win.z, row_h - 1.0);
        float sill = row < 0.5 && ground > fh + 0.3 ? 1.0 : max(0.75, 0.5 * (row_h - wh) + 0.15);
        bool windows = (part == 0 || part == 1 || part == 13 || (part == 3 && row > 0.5)) && whole && ww > 0.35
                       && W > 1.6 && uv.y > 0.0;
        if (curtain && windows && part != 3) {
            // Glass from edge to edge, a band of panel at each floor.
            float frame = 1.0 - band(fract(uv.x / cw), 0.04 / cw, 1.0 - 0.04 / cw, px.x / cw);
            float spandrel = 1.0 - band(y, 0.9, row_h - 0.25, px.y);
            vec3 pane = glass(cell, y / row_h, v_style.w) * 0.9 + v_accent * (0.55 + 0.5 * y / row_h);
            albedo = mix(pane, v_wall, max(spandrel * 0.92, frame));
            shine = (1.0 - max(spandrel, frame)) * 0.6;
            glow = (1.0 - max(spandrel, frame)) * step(hash(cell * 1.7 + v_style.w), 0.3) * lamps_on * vec3(1.0, 0.85, 0.6) * 0.6;
            windows = false;
        }
        if (windows) {
            if (kind > 2.5 && kind < 3.5) ww = cw - 0.35;         // a ribbon the width of the bay
            float inside = band(x, -0.5 * ww, 0.5 * ww, px.x) * band(y, sill, sill + wh, px.y);
            float frame_w = 0.07;
            float pane_in = band(x, -0.5 * ww + frame_w, 0.5 * ww - frame_w, px.x)
                          * band(y, sill + frame_w, sill + wh - frame_w, px.y);
            float bars = 0.0;
            if (kind > 0.5 && kind < 1.5) {                      // a cross
                bars = max(1.0 - smoothstep(0.02, 0.02 + px.x, abs(x)), 1.0 - smoothstep(0.02, 0.02 + px.y, abs(y - sill - 0.5 * wh)));
            } else if (kind > 1.5 && kind < 2.5) {               // a sash: one bar across
                bars = 1.0 - smoothstep(0.025, 0.025 + px.y, abs(y - sill - 0.5 * wh));
            } else if (kind > 3.5) {                             // two lights side by side
                bars = 1.0 - smoothstep(0.03, 0.03 + px.x, abs(x));
            }
            bars *= detail;
            float ledge = band(x, -0.5 * ww - 0.08, 0.5 * ww + 0.08, px.x) * band(y, sill - 0.09, sill, px.y) * detail;
            vec3 pane = glass(cell, (y - sill) / wh, v_style.w);
            albedo = mix(albedo, v_trim, max(inside, ledge));
            albedo = mix(albedo, pane, pane_in * (1.0 - bars));
            shine = pane_in * (1.0 - bars) * 0.5;
            glow = pane_in * (1.0 - bars) * max(pane - vec3(0.4), 0.0);
        }
        if (part == 3 && row < 0.5 && uv.y > 0.0) {
            // A shopfront: glass over a low wall, a sign above, a door in one bay.
            float bays = max(1.0, floor(W / 3.2));
            float bw = W / bays;
            float bay = clamp(floor(uv.x / bw), 0.0, bays - 1.0);
            float bx = uv.x - (bay + 0.5) * bw;
            float door_bay = floor(hash(vec2(v_style.w, 4.0)) * bays);
            bool is_door = abs(bay - door_bay) < 0.5;
            float top = ground - 1.0;
            float low = is_door && abs(bx) < 0.55 ? 0.06 : 0.55;
            float pane_in = band(bx, -0.5 * bw + 0.14, 0.5 * bw - 0.14, px.x) * band(uv.y, low, top, px.y);
            float post = is_door ? 1.0 - smoothstep(0.03, 0.03 + px.x, abs(abs(bx) - 0.55)) : 0.0;
            float rail = is_door ? 0.0 : 1.0 - smoothstep(0.025, 0.025 + px.y, abs(uv.y - (top - 0.7)));
            float sign = band(uv.y, top + 0.12, ground - 0.1, px.y) * band(uv.x, 0.25, W - 0.25, px.x);
            vec3 pane = glass(vec2(bay, 0.0) + v_style.w, uv.y / top, v_style.w + 5.0) * 1.15;
            pane += lamps_on * vec3(0.9, 0.8, 0.6) * 0.35 * step(0.4, hash(vec2(v_style.w, 8.0)));
            albedo = mix(albedo, v_trim * 0.6, band(uv.y, 0.0, top + 0.06, px.y));
            albedo = mix(albedo, pane, pane_in * (1.0 - max(post, rail) * detail));
            // The sign: its colour, with a paler block where the name would be.
            float name = band(uv.y, top + 0.3, ground - 0.28, px.y) * band(abs(uv.x - 0.5 * W), -1.0, min(0.3 * W, 2.6), px.x);
            float letters = step(0.35, hash(floor(vec2((uv.x - 0.5 * W) / 0.22, 0.0)) + v_style.w)) * detail;
            albedo = mix(albedo, v_accent, sign);
            albedo = mix(albedo, mix(v_accent, vec3(0.92), 0.85), sign * name * letters);
            shine = pane_in * 0.5;
            glow = pane_in * max(pane - vec3(0.45), 0.0);
        }
        if (part == 1 && uv.y > 0.0) {
            // The front door, with its frame and a step of light over it.
            float dx = uv.x - (0.5 + v_misc.z) * W;
            float dw = ground > 3.4 ? 1.7 : 0.95, dh = ground > 3.4 ? 2.5 : 2.05;
            float clear = band(dx, -0.5 * dw - 0.45, 0.5 * dw + 0.45, px.x) * band(uv.y, -0.1, dh + 0.5, px.y);
            albedo = mix(albedo, bare, clear);
            glow *= 1.0 - clear; shine *= 1.0 - clear;
            float frame = band(dx, -0.5 * dw - 0.09, 0.5 * dw + 0.09, px.x) * band(uv.y, 0.0, dh + 0.09, px.y);
            float leaf = band(dx, -0.5 * dw, 0.5 * dw, px.x) * band(uv.y, 0.0, dh, px.y);
            vec3 door = v_accent * (1.0 - 0.18 * detail * (1.0 - band(abs(dx), 0.1, 0.5 * dw - 0.1, px.x) * band(fract(uv.y / (0.5 * dh)), 0.1, 0.9, px.y * 2.0 / dh)));
            if (ground > 3.4) {                                    // a lobby's glass doors
                door = mix(glass(vec2(3.0, 0.0), uv.y / dh, v_style.w + 2.0) * 1.2 + lamps_on * vec3(0.5, 0.45, 0.35),
                           v_trim, 1.0 - smoothstep(0.03, 0.03 + px.x, abs(dx)));
            }
            albedo = mix(albedo, v_trim, frame);
            albedo = mix(albedo, door, leaf);
        }
        if (part == 11 && uv.y > 0.0) {
            // A barn's doors: two leaves, each braced with a cross.
            float dw = min(0.55 * W, 4.2), dh = min(v_misc.x - 0.6, 3.6);
            float dx = uv.x - 0.5 * W;
            float leaf = band(dx, -0.5 * dw, 0.5 * dw, px.x) * band(uv.y, 0.0, dh, px.y);
            vec2 q = vec2(fract(dx / (0.5 * dw) + 1.0), uv.y / dh);
            float edge = 1.0 - band(q.x, 0.07, 0.93, px.x / dw) * band(q.y, 0.05, 0.95, px.y / dh);
            float brace = 1.0 - smoothstep(0.045, 0.06, min(abs(q.x - q.y), abs(q.x + q.y - 1.0)) * 0.7);
            albedo = mix(albedo, mix(albedo * 0.82, v_trim, max(edge, brace)), leaf);
            float loft = band(dx, -0.6, 0.6, px.x) * band(uv.y, v_misc.x + 0.6, v_misc.x + 1.8, px.y) * step(v_misc.x + 2.0, H);
            albedo = mix(albedo, v_trim, loft);
            albedo = mix(albedo, vec3(0.05), loft * band(dx, -0.48, 0.48, px.x) * band(uv.y, v_misc.x + 0.72, v_misc.x + 1.68, px.y));
        }
        if (part == 12 && uv.y > 0.0) {
            // Up-and-over doors: as many as fit, ribbed.
            float tall = min(v_misc.x - 0.5, 4.4);
            float each = tall > 3.0 ? 4.6 : 3.4;
            float n = clamp(floor((W - 0.8) / each), 1.0, 4.0);
            float bw = W / n;
            float bx = uv.x - (clamp(floor(uv.x / bw), 0.0, n - 1.0) + 0.5) * bw;
            float dw = min(bw - 0.9, tall > 3.0 ? 3.8 : 2.6), dh = tall > 3.0 ? tall : 2.15;
            float leaf = band(bx, -0.5 * dw, 0.5 * dw, px.x) * band(uv.y, 0.0, dh, px.y);
            float frame = band(bx, -0.5 * dw - 0.08, 0.5 * dw + 0.08, px.x) * band(uv.y, 0.0, dh + 0.08, px.y);
            float rib = 1.0 - 0.22 * detail * step(0.86, fract(uv.y / 0.45));
            albedo = mix(albedo, v_trim, frame);
            albedo = mix(albedo, mix(v_trim, v_accent, 0.35) * rib, leaf);
        }
        if (part == 10) {
            // Under a gable: a small vent or window at the top of the house.
            float dx = uv.x - 0.5 * W;
            float vent = band(dx, -0.32, 0.32, px.x) * band(uv.y, 0.3 * H, 0.3 * H + 0.6, px.y) * step(1.6, H);
            albedo = mix(albedo, v_trim, vent);
            albedo = mix(albedo, vec3(0.07, 0.08, 0.1), vent * band(dx, -0.25, 0.25, px.x) * band(uv.y, 0.3 * H + 0.07, 0.3 * H + 0.53, px.y));
        }
        // What stands in the ground, and what the years have done.
        if (uv.y <= 0.0) albedo = vec3(0.33, 0.33, 0.32) * (0.9 + 0.1 * hash(floor(uv * 1.5)));
        float streak = hash(vec2(floor(uv.x / 0.35), v_style.w));
        float grime = age * (0.55 * smoothstep(1.4, 0.0, uv.y) + 0.35 * streak * smoothstep(H - 2.5, H, uv.y) * detail);
        albedo = mix(albedo, albedo * vec3(0.48, 0.44, 0.38), clamp(grime, 0.0, 0.8));
    }

    // Light: flat faces, so the surface's own slope gives the normal.
    vec3 N = normalize(cross(dFdx(v_world), dFdy(v_world)));
    vec3 V = normalize(cam_pos - v_world);
    if (dot(N, V) < 0.0) N = -N;
    vec3 L = normalize(light_dir);
    float w = clamp(wetness, 0.0, 1.0);
    albedo *= mix(1.0, 0.85, w);
    float sun = 0.75 * max(dot(N, L), 0.0) * sun_visible(v_world, N);
    vec3 col = albedo * (sky_lit(N) + sun * light_color);
    if (headlight_intensity > 0.0 && dist < headlight_range * 1.2) {
        vec3 Hd = normalize(headlight_dir);
        float hl = 0.0;
        for (int i = 0; i < 2; ++i) {
            vec3 to = v_world - (i == 0 ? headlight_pos0 : headlight_pos1);
            float d = length(to);
            if (d < headlight_range && d > 0.001) {
                float spot = max(dot(to / d, Hd), 0.0);
                float fall = 1.0 - d / headlight_range;
                hl += spot * fall * fall * max(abs(dot(N, Hd)), 0.25);
            }
        }
        col += albedo * headlight_intensity * hl;
    }
    col += shine * pow(max(dot(V, reflect(-L, N)), 0.0), 24.0) * step(0.001, sun) * light_color;
    col += glow;

    float dens = max(fog_density, 0.0);
    float far = dist * (1.0 + clamp(0.20 * exp(-0.02 * max(v_world.y, 0.0)), 0.0, 0.20));   // as the rest of the scene
    float f = clamp(exp(-pow(dens * far, 2.0)), 0.0, 1.0);
    col = mix(fog_color, col, f);
    fragColor = vec4(pow(max(col, 0.0), vec3(1.0 / 2.2)), 1.0);
}
"""


def instance_rows(buildings: Sequence[Building]) -> np.ndarray:
    rows = np.asarray([b.row() for b in buildings], dtype="f4").reshape(-1, INSTANCE_FLOATS)
    return rows


class BuildingRenderer:
    """The scene's models on the graphics card, and every building drawn from them."""

    def __init__(self, ctx, models: Sequence[BuildingModel], buildings: Sequence[Building]) -> None:
        self.ctx = ctx
        self.program = ctx.program(
            vertex_shader=VERTEX,
            fragment_shader=with_light(FRAGMENT.replace("out vec4 fragColor;\n", "out vec4 fragColor;\n" + SHADOW_GLSL, 1)))
        self._items: list = []
        self._draws: List[tuple] = []
        rows = instance_rows(buildings)
        which = np.array([b.model for b in buildings], dtype=int)
        for index, model in enumerate(models):
            mine = rows[which == index]
            if not len(mine):
                continue
            vbo = ctx.buffer(np.ascontiguousarray(model.vertices, dtype="f4").tobytes())
            inst = ctx.buffer(np.ascontiguousarray(mine).tobytes())
            vao = ctx.vertex_array(self.program, [(vbo, VERTEX_FORMAT, *VERTEX_NAMES),
                                                  (inst, INSTANCE_FORMAT, *INSTANCE_NAMES)])
            self._items += [vbo, inst, vao]
            self._draws.append((vao, len(mine)))
        self.triangles = int(sum(models[b.model].triangles for b in buildings))

    def draw(self, mvp: np.ndarray, uniforms: Optional[Dict[str, object]] = None) -> None:
        import moderngl

        if not self._draws:
            return
        program = self.program
        program["mvp"].write(np.asarray(mvp, dtype="f4").T.tobytes())
        for key, value in (uniforms or {}).items():
            if key in program:
                program[key].value = value
        for vao, count in self._draws:
            vao.render(moderngl.TRIANGLES, instances=count)

    def release(self) -> None:
        for item in self._items:
            item.release()
        self.program.release()
        self._items, self._draws = [], []


def baked(models: Sequence[BuildingModel], buildings: Sequence[Building]) -> np.ndarray:
    """Every building's triangles where they stand: ``(n, 10)`` x y z, normal, r g b a.

    For what does not draw with the shader: radar and lidar, the map preview,
    tests.  The colour is the wall's or the roof's.
    """
    out = []
    for b in buildings:
        v = np.asarray(models[b.model].vertices, dtype=float).reshape(-1, VERTEX_FLOATS)
        p = v[:, 0:3] * np.array([b.width, b.height, b.depth]) + v[:, 3:6]
        c, s = np.cos(b.rotation), np.sin(b.rotation)
        world = np.column_stack([b.center[0] + p[:, 0] * c + p[:, 2] * s, b.base_height + p[:, 1],
                                 b.center[1] - p[:, 0] * s + p[:, 2] * c])
        tri = world.reshape(-1, 3, 3)
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
        part = v[:, 15].astype(int)
        colour = np.where(np.isin(part, (ROOF, FLAT))[:, None], np.array(b.roof), np.array(b.wall)) ** (1 / 2.2)
        out.append(np.column_stack([world, np.repeat(normal, 3, axis=0), colour, np.ones(len(world))]))
    if not out:
        return np.zeros((0, 10), dtype="f4")
    return np.concatenate(out).astype("f4")


__all__ = ["BuildingRenderer", "FRAGMENT", "VERTEX", "baked", "instance_rows"]

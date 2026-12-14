"""Sun glare: the veil of light over the whole picture when driving into a low sun.

One blend over the screen on frames where the sun is in view, and nothing on
the rest.  Whether the sun is behind a hill or a building is worked out here
by looking along the line to it (a score of ground heights, and the buildings'
boxes all at once), so nothing is ever read back from the graphics card; the
glare eases in and out over a few frames as the sun comes and goes.
"""

from __future__ import annotations

import moderngl
import numpy as np

from .sky import linear, smoothstep

EASE = 0.35           # how far the glare moves towards what shows of the sun, each frame
STRENGTH = 0.50       # the veil at its strongest: this much light added at the sun
SUN_EDGE = (-0.004, 0.012)    # rad the line to the sun clears a thing by: hidden, to fully showing
REACH = np.geomspace(8.0, 1500.0, 20)     # m along the line to the sun at which the ground is looked at

VERTEX = """
#version 330
in vec2 in_pos;
uniform vec2 centre;
uniform vec2 half_size;
out vec2 v_ndc;
void main() {
    v_ndc = centre + in_pos * half_size;
    gl_Position = vec4(v_ndc, 1.0, 1.0);     // as far away as the sky
}
"""

FRAGMENT = """
#version 330
in vec2 v_ndc;
uniform vec2 sun;          // where the sun is on the screen
uniform float aspect;
uniform vec3 colour;
uniform float strength;
out vec4 fragColor;
void main() {
    vec2 d = (v_ndc - sun) * vec2(aspect, 1.0);
    float r2 = dot(d, d);
    // A wide veil, a tighter bloom round the sun, and a faint streak across it.
    float veil = 0.42 * exp(-r2 * 0.9) + 0.40 * exp(-r2 * 9.0) + 0.18 * exp(-d.y * d.y * 700.0 - d.x * d.x * 1.6);
    fragColor = vec4(colour * strength * veil, 1.0);
}
"""


def _boxes(buildings):
    """Every building as a box: centre, its two axes on the map, half its footprint, and its top."""
    rows = [(b.center[0], b.center[1], b.rotation, 0.5 * b.width, 0.5 * b.depth, b.top) for b in buildings]
    box = np.array(rows, dtype=float).reshape(-1, 6)
    return box, np.cos(box[:, 2]), np.sin(box[:, 2])


def sun_shows(eye, sun_dir, terrain=None, boxes=None) -> float:
    """How much of the sun shows from ``eye``: 0 behind a hill or a building, 1 in the clear.

    Trees and traffic do not count: the sun comes through and round them.
    """
    eye, sun_dir = np.asarray(eye, dtype=float), np.asarray(sun_dir, dtype=float)
    clear = np.inf
    if terrain is not None:
        for reach in REACH:
            x, z = eye[0] + sun_dir[0] * reach, eye[2] + sun_dir[2] * reach
            ground = float(terrain.get_height(x, z, include_features=False))
            clear = min(clear, (eye[1] + sun_dir[1] * reach - ground) / reach)
            if clear < SUN_EDGE[0]:
                return 0.0
    if boxes is not None and len(boxes[0]):
        box, cos, sin = boxes
        px, pz = eye[0] - box[:, 0], eye[2] - box[:, 1]
        # Along each box's own two axes (its front faces (sin, cos) on the map).
        along = np.stack([px * cos - pz * sin, px * sin + pz * cos])
        going = np.stack([sun_dir[0] * cos - sun_dir[2] * sin, sun_dir[0] * sin + sun_dir[2] * cos])
        going = np.where(np.abs(going) < 1e-9, 1e-9, going)
        half = np.stack([box[:, 3], box[:, 4]])
        one, other = (-half - along) / going, (half - along) / going
        enters = np.maximum(np.minimum(one, other).max(axis=0), 0.0)
        leaves = np.maximum(one, other).min(axis=0)
        hit = leaves > enters
        if np.any(hit):
            reach = np.maximum(enters[hit], 1.0)
            clear = min(clear, float(np.min((eye[1] + sun_dir[1] * reach - box[hit, 5]) / reach)))
    return smoothstep(SUN_EDGE[0], SUN_EDGE[1], clear)


class SunGlare:
    def __init__(self, ctx):
        self.ctx = ctx
        quad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, -1, 1, 1, -1, 1], dtype="f4").tobytes())
        self.veil = ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        self.veil_vao = ctx.vertex_array(self.veil, quad, "in_pos")
        self._seen = {}       # picture size -> (where the sun was on it, how much of it showed, eased)
        self._boxes = (None, None)

    def draw(self, scene, mvp, size, terrain=None, buildings=None) -> float:
        """Draw the glare for this frame; returns its strength (0 when there is none)."""
        look = scene.sky_look
        sun_dir = np.asarray(scene.light_dir, dtype=float)
        height = float(sun_dir[1])
        # How strong it could be: a low sun, in clear air, glares most.
        raining = scene.precipitation == "rain" and scene.rain_intensity > 0.0
        deck = smoothstep(0.75, 1.0, max(look.cover, 0.75 + 0.25 * scene.rain_intensity if raining else 0.0))
        could = (smoothstep(-0.06, 0.02, height) * (0.30 + 0.70 * (1.0 - smoothstep(0.05, 0.45, height)))
                 * (1.0 - deck) * (1.0 - 0.45 * look.cover) * float(np.exp(-(scene.fog_density * 250.0) ** 2)))
        eye = np.asarray(scene.camera_pos, dtype=float)
        clip = np.asarray(mvp, dtype=float) @ np.append(eye + sun_dir * 1000.0, 1.0)
        sun = (float(clip[0] / clip[3]), float(clip[1] / clip[3])) if clip[3] > 1e-6 else None
        if could < 0.01 or sun is None or max(abs(sun[0]), abs(sun[1])) > 1.25:
            self._seen.pop(size, None)
            return 0.0
        if buildings is not self._boxes[0]:
            self._boxes = (buildings, _boxes(buildings) if buildings else None)
        shows = sun_shows(eye, sun_dir, terrain, self._boxes[1])
        # Fading out as the sun leaves the picture, and easing after it from frame to frame
        # (but not across a cut to another view).
        shows *= 1.0 - smoothstep(0.95, 1.25, max(abs(sun[0]), abs(sun[1])))
        before = self._seen.get(size)
        if before is not None and abs(before[0][0] - sun[0]) + abs(before[0][1] - sun[1]) < 0.12:
            shows = before[1] + EASE * (shows - before[1])
        self._seen[size] = (sun, shows)

        strength = STRENGTH * could * shows
        ctx = self.ctx
        width, height_px = size
        if strength > 0.004:
            was_wire, ctx.wireframe = ctx.wireframe, False
            warm = 0.5 * linear(look.warm) + 0.5 * np.array([1.0, 0.5, 0.2])
            colour = (warm + (np.array([1.0, 0.97, 0.90]) - warm) * smoothstep(0.0, 0.35, height)) ** (1.0 / 2.2)
            ctx.disable(moderngl.DEPTH_TEST)
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.ONE, moderngl.ONE
            self.veil["centre"].value = (0.0, 0.0)
            self.veil["half_size"].value = (1.0, 1.0)
            self.veil["sun"].value = sun
            self.veil["aspect"].value = width / height_px
            self.veil["colour"].value = tuple(float(c) for c in colour)
            self.veil["strength"].value = float(strength)
            self.veil_vao.render(moderngl.TRIANGLES)
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            ctx.enable(moderngl.DEPTH_TEST)
            ctx.wireframe = was_wire
        return float(strength)

"""Lamps that give their own light: street lamps and signal lenses.

Drawn through the ground's shader a lamp is only as bright as the sun makes
it, and at night goes out.  Here a lit lens shows its own colour whatever the
hour, and after dark each street lamp has a soft halo round it.
"""

from __future__ import annotations

import numpy as np

VERTEX = """
#version 330
in vec3 in_vert;
in vec4 in_color;
uniform mat4 mvp;
uniform vec3 cam_pos;
out vec4 color;
out float dist;
void main() {
    gl_Position = mvp * vec4(in_vert, 1.0);
    color = in_color;
    dist = length(in_vert - cam_pos);
}
"""

FRAGMENT = """
#version 330
in vec4 color;
in float dist;
uniform vec3 light_color;
uniform float ambient_k;
uniform float fog_density;
uniform vec3 fog_color;
out vec4 fragColor;
void main() {
    // A bright colour is a lamp that is on, and shines; a dark one is a lens that is off, and is only lit.
    float on = smoothstep(0.35, 0.7, max(color.r, max(color.g, color.b)));
    vec3 lit = color.rgb * (ambient_k + 0.6) * light_color;
    vec3 col = mix(lit, color.rgb * 1.15, on);
    // Light carries through haze further than the thing it comes from.
    float dens = max(fog_density * (0.5 + 0.5 * ambient_k), 0.0) * mix(1.0, 0.45, on);
    col = mix(fog_color, col, clamp(exp(-pow(dens * dist, 2.0)), 0.0, 1.0));
    fragColor = vec4(pow(max(col, 0.0), vec3(1.0 / 2.2)), 1.0);
}
"""

HALO_VERTEX = """
#version 330
in vec3 in_centre;
in vec2 in_corner;
uniform mat4 mvp;
uniform vec3 cam_pos;
uniform vec3 cam_right;
uniform vec3 cam_up;
uniform float size;
out vec2 at;
out float dist;
void main() {
    vec3 p = in_centre + (cam_right * in_corner.x + cam_up * in_corner.y) * size;
    gl_Position = mvp * vec4(p, 1.0);
    at = in_corner;
    dist = length(in_centre - cam_pos);
}
"""

HALO_FRAGMENT = """
#version 330
in vec2 at;
in float dist;
uniform vec3 tint;
uniform float strength;
uniform float fog_density;
out vec4 fragColor;
void main() {
    float r = length(at);
    float core = exp(-r * r * 18.0);
    float haze = exp(-r * 3.2) * (1.0 - smoothstep(0.75, 1.0, r));
    // Haze in the air makes a bigger, softer halo; far lamps fade out.
    float thick = clamp(fog_density * 25.0, 0.0, 1.0);
    float a = (core * 0.9 + haze * (0.22 + 0.5 * thick)) * strength * exp(-dist / 260.0);
    fragColor = vec4(tint * a, a);
}
"""


class LampGlow:
    """The program lit lenses are drawn with, and the halos of street lamps."""

    def __init__(self, ctx, glow: np.ndarray) -> None:
        self.ctx = ctx
        self.program = ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        self.halo = ctx.program(vertex_shader=HALO_VERTEX, fragment_shader=HALO_FRAGMENT)
        self._vbo = self._vao = None
        panels = np.asarray(glow, dtype="f4").reshape(-1, 6, 7)
        if len(panels):
            centres = panels[:, :, :3].mean(axis=1)
            corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]], dtype="f4")
            data = np.hstack([np.repeat(centres, 6, axis=0), np.tile(corners, (len(centres), 1))]).astype("f4")
            self._vbo = ctx.buffer(data.tobytes())
            self._vao = ctx.vertex_array(self.halo, [(self._vbo, "3f 2f", "in_centre", "in_corner")])

    def draw_halos(self, mvp, scene, dark: float) -> None:
        """Halos round the street lamps; ``dark`` is 0 by day and 1 at night."""
        import moderngl

        if self._vao is None or dark <= 0.01:
            return
        ctx, halo = self.ctx, self.halo
        halo["mvp"].write(np.asarray(mvp, dtype="f4").T.tobytes())
        halo["cam_pos"].value = tuple(scene.camera_pos)
        halo["cam_right"].value = tuple(scene.camera_right)
        halo["cam_up"].value = tuple(scene.camera_up)
        halo["size"].value = 1.7
        halo["tint"].value = (1.0, 0.9, 0.66)
        halo["strength"].value = float(dark)
        halo["fog_density"].value = float(scene.fog_density)
        target = ctx.fbo
        was_wire = ctx.wireframe
        ctx.wireframe = False
        target.depth_mask = False
        ctx.blend_func = moderngl.ONE, moderngl.ONE            # light adds to what is behind it
        try:
            self._vao.render(moderngl.TRIANGLES)
        finally:
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            target.depth_mask = True
            ctx.wireframe = was_wire

    def release(self) -> None:
        for item in (self._vao, self._vbo, self.program, self.halo):
            if item is not None:
                item.release()

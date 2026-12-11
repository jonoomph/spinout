"""Render pictures of a generated road world without opening a window.

    .venv/bin/python -m tools.road_preview --template interchange --seed 3

Writes PNG files (an overview and close-ups of junctions, bridges and tunnels)
to ``debug/roads``.  Used to check new road features by eye.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

VERT = """
#version 330
uniform mat4 mvp;
in vec3 in_vert;
in vec4 in_color;
in vec3 in_normal;
out vec4 v_color;
out vec3 v_pos;
out vec3 v_normal;
void main() {
    gl_Position = mvp * vec4(in_vert, 1.0);
    v_color = in_color;
    v_pos = in_vert;
    v_normal = in_normal;
}
"""

FRAG = """
#version 330
in vec4 v_color;
in vec3 v_pos;
in vec3 v_normal;
out vec4 f_color;
uniform vec3 sun;
uniform vec3 eye;
void main() {
    vec3 n = normalize(v_normal);
    if (dot(n, eye - v_pos) < 0.0) n = -n;
    float light = 0.45 + 0.55 * max(dot(n, normalize(sun)), 0.0);
    float fog = clamp(length(v_pos - eye) / 5000.0, 0.0, 0.5);
    vec3 c = v_color.rgb * light;
    f_color = vec4(mix(c, vec3(0.72, 0.8, 0.9), fog), 1.0);
}
"""


def look_at(eye, target, up=(0.0, 1.0, 0.0)):
    eye, target, up = (np.asarray(v, dtype=float) for v in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def perspective(fov_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov_deg) / 2.0)
    m = np.zeros((4, 4))
    m[0, 0], m[1, 1] = f / aspect, f
    m[2, 2], m[2, 3] = (far + near) / (near - far), 2 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


class Scene:
    """Meshes of one world, ready to be drawn from any camera."""

    def __init__(self, world, size=(1280, 800)):
        import moderngl

        self.world = world
        self.size = size
        try:
            self.ctx = moderngl.create_standalone_context(backend="egl")
        except Exception:
            self.ctx = moderngl.create_standalone_context()
        self.prog = self.ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
        self.fbo = self.ctx.framebuffer(
            color_attachments=[self.ctx.texture(size, 4)],
            depth_attachment=self.ctx.depth_renderbuffer(size),
        )
        self.vaos = []
        for verts in world.meshes():
            if len(verts) == 0:
                continue
            self.vaos.append(self._vao(verts))

    def _vao(self, verts):
        """Triangles ``x y z r g b a`` with a flat normal worked out per triangle."""
        verts = np.asarray(verts, dtype="f4").reshape(-1, 7)
        verts = verts[: len(verts) // 3 * 3]
        tri = verts[:, :3].reshape(-1, 3, 3)
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
        data = np.hstack([verts, np.repeat(normal, 3, axis=0)]).astype("f4")
        vbo = self.ctx.buffer(data.tobytes())
        return self.ctx.vertex_array(self.prog, [(vbo, "3f 4f 3f", "in_vert", "in_color", "in_normal")])

    def render(self, eye, target, path, fov=55.0, extra=(), up=(0.0, 1.0, 0.0)):
        import moderngl
        from PIL import Image

        self.fbo.use()
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.clear(0.72, 0.8, 0.9, 1.0)
        # The game's world is left-handed (x to the right when looking along
        # +z), so mirror the standard view to show roads the right way round.
        mirror = np.diag([-1.0, 1.0, 1.0, 1.0])
        mvp = perspective(fov, self.size[0] / self.size[1], 0.3, 4000.0) @ mirror @ look_at(eye, target, up)
        self.prog["mvp"].write(mvp.T.astype("f4").tobytes())
        self.prog["sun"].value = (0.4, 0.8, 0.3)
        self.prog["eye"].value = tuple(float(v) for v in eye)
        for vao in self.vaos:
            vao.render()
        for verts in extra:
            if len(verts) == 0:
                continue
            vao = self._vao(verts)
            vao.render()
            vao.release()
        image = Image.frombytes("RGBA", self.size, self.fbo.read(components=4)).transpose(Image.FLIP_TOP_BOTTOM)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        image.convert("RGB").save(path)
        return path


def main(argv=None) -> None:
    from src.sim.roads.world import build_world

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default="debug/roads")
    args = parser.parse_args(argv)

    world = build_world(np.random.default_rng(args.seed), template=args.template)
    scene = Scene(world)
    tag = f"{world.network.template}_{args.seed}"
    out = Path(args.out)
    for name, eye, target in world.viewpoints():
        print(scene.render(eye, target, out / f"{tag}_{name}.png"))


if __name__ == "__main__":
    main()

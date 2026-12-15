"""Write a self-contained HTML page for reviewing what lies in the road.

Run from the repository root::

    .venv/bin/python -m tools.debris_review [--out debug/debris_review.html] [--count 6] [--seed 1]

Every kind of thing (``src.sim.debris.KINDS``) is shown ``--count`` times, each its own
size, colour and the way it fell: a picture, its size, whether the radar sees it, whether it
is low enough to pass between the wheels, and what striking it costs.  Below them, a map of
one world for each level a drive can draw (``debris.LEVELS``), showing where they lie: in the
car's lane, at its edge, off the road; and the road's potholes.  Each card has a feedback
box; "Copy all feedback" collects the filled-in ones as ``id: feedback`` lines.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import math
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image, ImageDraw

from src.sim.debris import KINDS, LEVELS, SOFT, make, scatter, strike_cost
from src.sim.utils import compute_mvp
from tools.asset_review import CSS, JS

CLEARANCE = 0.12             # lower than this passes under the car (``hazards.Gains.clearance``)

VS = """
#version 330
in vec3 in_pos; in vec3 in_normal; in vec4 in_color; uniform mat4 mvp; out vec3 n; out vec3 col; out vec3 p;
void main() { n = in_normal; col = in_color.rgb; p = in_pos; gl_Position = mvp * vec4(in_pos, 1.0); }
"""
FS = """
#version 330
in vec3 n; in vec3 col; in vec3 p; uniform float ground; out vec4 c;
void main() {
    if (ground > 0.5) {
        float line = step(0.96, fract(p.x)) + step(0.96, fract(p.z));          // a mark every metre
        c = vec4(vec3(0.33, 0.33, 0.34) + 0.05 * min(line, 1.0), 1.0);
        return;
    }
    float d = max(dot(normalize(n), normalize(vec3(-0.45, 0.8, 0.55))), 0.0);
    c = vec4(col * (0.42 + 0.75 * d), 1.0);
}
"""


class Studio:
    """Draws things lying on a stretch of road to pictures, without a window."""

    def __init__(self, size=(300, 210), samples: int = 4) -> None:
        import moderngl

        self.ctx = moderngl.create_standalone_context()
        self.size = size
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.target = self.ctx.framebuffer([self.ctx.renderbuffer(size, 4, samples=samples)],
                                           self.ctx.depth_renderbuffer(size, samples=samples))
        self.resolve = self.ctx.framebuffer([self.ctx.renderbuffer(size, 4)])
        self.prog = self.ctx.program(vertex_shader=VS, fragment_shader=FS)
        e = 40.0
        quad = np.zeros((6, 10), dtype="f4")
        quad[:, :3] = [[-e, 0, -e], [e, 0, -e], [e, 0, e], [-e, 0, -e], [e, 0, e], [-e, 0, e]]
        quad[:, 4] = 1.0
        self.ground = self._vao(quad)

    def _vao(self, mesh: np.ndarray):
        return self.ctx.vertex_array(self.prog, [(self.ctx.buffer(np.ascontiguousarray(mesh, dtype="f4").tobytes()),
                                                  "3f 3f 4f", "in_pos", "in_normal", "in_color")])

    def shot(self, mesh: np.ndarray, reach: float) -> Image.Image:
        """``mesh`` (lying about the origin) from a little above, as from a car coming up to it."""
        import moderngl

        eye = np.array([0.75 * reach, 0.55 * reach + 0.25, -1.25 * reach])
        look = np.array([0.0, max(0.12 * reach, 0.5 * float(np.asarray(mesh)[:, 1].max())), 0.0])
        forward = (look - eye) / np.linalg.norm(look - eye)
        right = np.cross(forward, [0.0, 1.0, 0.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        mvp = np.asarray(compute_mvp(self.size[0], self.size[1], eye, right, forward, up, fov_deg=32.0), dtype="f4")
        self.target.use()
        self.target.clear(0.56, 0.65, 0.74, 1.0, depth=1.0)
        self.prog["mvp"].write(mvp.T.tobytes())
        self.prog["ground"].value = 1.0
        self.ground.render(moderngl.TRIANGLES)
        self.prog["ground"].value = 0.0
        vao = self._vao(mesh)
        vao.render(moderngl.TRIANGLES)
        vao.release()
        self.ctx.copy_framebuffer(self.resolve, self.target)
        return Image.frombytes("RGB", self.size, self.resolve.read(components=3)).transpose(Image.FLIP_TOP_BOTTOM)


def _png(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _card(asset_id: str, meta: str, picture: str) -> str:
    safe = html.escape(asset_id, quote=True)
    return (f'<div class="card"><div class="pic"><img alt="{safe}" src="{picture}"></div><div class="id">{safe}</div>'
            f'<div class="meta">{meta}</div><textarea data-id="{safe}" placeholder="feedback"></textarea></div>')


def kind_cards(studio: Studio, kind, count: int, seed: int) -> List[str]:
    cards = []
    for n in range(count):
        rng = np.random.default_rng([seed, n, sum(map(ord, kind.name))])
        item = make(kind, rng, (0.0, 0.0, 0.0), float(rng.uniform(0.0, 2.0 * math.pi)))
        reach = max(1.1, 2.1 * max(item.half_len, item.half_wid, 0.9 * item.height))
        meta = (f"{2 * item.half_len:.2f} &times; {2 * item.half_wid:.2f} &times; {item.height:.2f} m<br>"
                f"radar: {'sees it' if item.radar else 'nothing back'}"
                f" &middot; {'low: may pass between the wheels' if item.height < CLEARANCE else 'stands up: gone round'}<br>"
                f"striking it costs {strike_cost(item, 4.5):.0f} at 10 mph, {strike_cost(item, 13.4):.0f} at 30 mph"
                f"{' (soft)' if item.kind in SOFT else ''}")
        cards.append(_card(f"{kind.name}-{n + 1}", meta, _png(studio.shot(item.mesh, reach))))
    return cards


WHERE = {"lane": (214, 48, 49), "edge": (230, 140, 20), "off": (60, 110, 200)}


def level_map(seed: int, level: str, size: int = 760):
    """A map of one world with what a drive at ``level`` finds lying about it, and what it counts."""
    from src.sim.holes import Holes
    from src.sim.roads.world import build_world

    world = build_world(np.random.default_rng(seed), template="town" if level == "lots" else None)
    debris = scatter(world, world.look_seed, level)
    holes = Holes.of(world)
    pts = [np.asarray(b.edge.points_at(np.linspace(0.0, b.edge.length, max(int(b.edge.length / 4.0), 2))))
           for b in world.built.edges.values()]
    every = np.concatenate(pts)
    lo, hi = every.min(axis=0) - 30.0, every.max(axis=0) + 30.0
    scale = size / float(max(hi - lo))
    to = lambda p: tuple(((np.asarray(p, dtype=float) - lo) * scale).round().astype(int))
    image = Image.new("RGB", (int((hi[0] - lo[0]) * scale) + 1, int((hi[1] - lo[1]) * scale) + 1), (226, 232, 220))
    draw = ImageDraw.Draw(image)
    for b, line in zip(world.built.edges.values(), pts):
        draw.line([to(p) for p in line], fill=(120, 122, 126), width=max(int(2.0 * b.edge.spec.half_width * scale), 2))
    route = np.asarray(world.route.points)
    draw.line([to(p) for p in route[::3]], fill=(250, 250, 250), width=1)
    for x, z in zip(holes.x, holes.z):
        cx, cy = to((x, z))
        draw.point((cx, cy), fill=(20, 20, 20))
    for item in debris.items:
        cx, cy = to((item.x, item.z))
        r = 4 if item.where != "off" else 3
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=WHERE[item.where], outline=(0, 0, 0))
    sx, sy = to(route[0])
    draw.rectangle((sx - 5, sy - 5, sx + 5, sy + 5), outline=(0, 120, 0), width=2)
    where = [i.where for i in debris.items]
    counts = (f"{where.count('lane')} in the lane, {where.count('edge')} at its edge, {where.count('off')} off the road"
              f" &middot; {len(holes)} potholes &middot; route {world.route.length / 1000.0:.1f} km")
    return image, counts


def build_page(count: int = 6, seed: int = 1) -> str:
    studio = Studio()
    shares = ", ".join(f"{name} {share * 100:.0f}%" for name, share in LEVELS.items())
    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>Road junk review</title><style>{CSS} .map img{{max-width:100%;border-radius:6px}}"
        " .key span{display:inline-block;width:11px;height:11px;border-radius:6px;margin:0 4px 0 12px;"
        "border:1px solid #000;vertical-align:middle}</style></head><body>",
        "<h1>Road junk review</h1>",
        "<div class='top'><p>Everything that can lie in the road, each kind in several sizes, colours and "
        "lies (the road is marked every metre), then where a drive finds them at each level it can draw "
        f"({html.escape(shares)}).  Type feedback under anything, then copy it all.</p>",
        "<textarea id='general' placeholder='General notes' style='height:70px'></textarea>",
        "<p><button type='button' onclick='copyAll()'>Copy all feedback</button><span id='status'></span></p>",
        "<textarea id='out' readonly></textarea></div>",
        "<h2>The things</h2>",
    ]
    for kind in KINDS:
        parts.append(f"<h3>{html.escape(kind.name)}</h3><div class='grid wide'>"
                     f"{''.join(kind_cards(studio, kind, count, seed))}</div>")
    parts.append("<h2>Where they lie</h2><p class='key'>"
                 "<span style='background:rgb(214,48,49)'></span>in the car's lane"
                 "<span style='background:rgb(230,140,20)'></span>at its edge"
                 "<span style='background:rgb(60,110,200)'></span>off the road"
                 "<span style='background:#141414;width:5px;height:5px'></span>pothole"
                 " &nbsp; white line: the route, green box: the start</p>")
    for k, level in enumerate(name for name in LEVELS if name != "none"):
        image, counts = level_map(seed + k, level)
        parts.append(f"<h3>{html.escape(level)}</h3><div class='card map'><img alt='{level}' src='{_png(image)}'>"
                     f"<div class='meta'>{counts}</div>"
                     f"<textarea data-id='placement-{level}' placeholder='feedback'></textarea></div>")
    parts.append(f"<script>{JS}</script></body></html>")
    return "".join(parts)


def write_page(path="debug/debris_review.html", count: int = 6, seed: int = 1) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_page(count, seed), encoding="utf-8")
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="debug/debris_review.html")
    parser.add_argument("--count", type=int, default=6, help="how many of each kind")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    path = write_page(args.out, args.count, args.seed)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

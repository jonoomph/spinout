"""Write a self-contained HTML page for reviewing buildings.

Run from the repository root::

    .venv/bin/python -m tools.building_review [--out debug/building_review.html] [--count 8] [--seed 1]

A scene makes a couple of dozen shapes and stands every building from them.
The page shows what one scene's shapes become: for each kind, ``--count``
buildings with their own size and finish, each a card with a picture from
the front and from behind, an id, its numbers and a feedback box.  The last
sections show the same buildings at night and a street of them.  "Copy all
feedback" collects the filled-in boxes as ``id: feedback`` lines.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import math
from pathlib import Path
from typing import List, Sequence

import numpy as np
from PIL import Image

from src.sim.buildings import KINDS, BuildingRenderer, make_models, sample
from src.sim.buildings.models import Building
from src.sim.utils import compute_mvp
from tools.asset_review import CSS, JS

MATERIALS = ("plaster", "brick", "siding", "planks", "metal sheet", "concrete", "glass", "stone")
ROOFS = ("shingle", "seamed metal", "gravel", "tile")
EXTRA_CSS = ".pic{background:#8fa6bd;padding:0;overflow:hidden} .pic img{display:block;width:100%}"
GROUND_VS = """
#version 330
in vec3 in_vert; uniform mat4 mvp; out vec3 p;
void main() { p = in_vert; gl_Position = mvp * vec4(in_vert, 1.0); }
"""
GROUND_FS = """
#version 330
in vec3 p; uniform vec3 tint; out vec4 c;
void main() { float g = 0.5 + 0.5 * step(0.5, fract(p.x / 10.0)) * step(0.5, fract(p.z / 10.0));
              c = vec4(tint * (0.94 + 0.06 * g), 1.0); }
"""


class Studio:
    """Draws buildings to pictures, without a window."""

    def __init__(self, size=(520, 360), samples: int = 4) -> None:
        import moderngl

        self.ctx = moderngl.create_standalone_context()
        self.size = size
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.target = self.ctx.framebuffer([self.ctx.renderbuffer(size, 4, samples=samples)],
                                           self.ctx.depth_renderbuffer(size, samples=samples))
        self.resolve = self.ctx.framebuffer([self.ctx.renderbuffer(size, 4)])
        self.ground = self.ctx.program(vertex_shader=GROUND_VS, fragment_shader=GROUND_FS)
        e = 4000.0
        quad = np.array([[-e, 0, -e], [e, 0, -e], [e, 0, e], [-e, 0, -e], [e, 0, e], [-e, 0, e]], dtype="f4")
        self.ground_vao = self.ctx.vertex_array(self.ground, [(self.ctx.buffer(quad.tobytes()), "3f", "in_vert")])

    def shot(self, models, buildings: Sequence[Building], eye, look, fov: float = 32.0, night: bool = False) -> Image.Image:
        import moderngl

        eye, look = np.asarray(eye, dtype=float), np.asarray(look, dtype=float)
        forward = (look - eye) / np.linalg.norm(look - eye)
        right = np.cross(forward, [0.0, 1.0, 0.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        mvp = compute_mvp(self.size[0], self.size[1], eye, right, forward, up, fov_deg=fov)
        # The game's far plane is 200 m; a tower needs more to fit in a picture.
        near, far = 0.5, 900.0
        proj = np.array(mvp @ np.linalg.inv(self._view(eye, right, up, forward)), dtype=float)
        proj[2, 2], proj[2, 3] = -(far + near) / (far - near), -2.0 * far * near / (far - near)
        mvp = (proj @ self._view(eye, right, up, forward)).astype("f4")
        sky = (0.02, 0.025, 0.05) if night else (0.56, 0.65, 0.74)
        self.target.use()
        self.target.clear(*sky, 1.0, depth=1.0)
        self.ground["mvp"].write(mvp.T.tobytes())
        self.ground["tint"].value = (0.03, 0.035, 0.035) if night else (0.42, 0.47, 0.36)
        self.ground_vao.render(moderngl.TRIANGLES)
        renderer = BuildingRenderer(self.ctx, models, buildings)
        sun = 0.04 if night else 1.0
        renderer.draw(mvp, {
            "cam_pos": tuple(eye), "light_dir": (-0.45, 0.8, 0.55), "light_color": (sun * 1.25,) * 3 if not night else (0.25, 0.28, 0.4),
            "ambient_k": 0.002 + 0.2 * (0.3 if night else 1.0), "fog_density": 0.0, "fog_color": sky, "wetness": 0.0,
            "lamps_on": 1.0 if night else 0.0, "headlight_intensity": 0.0, "headlight_range": 1.0,
            "sky_light": (0.005, 0.006, 0.01) if night else (0.21, 0.24, 0.30),
            "ground_light": (0.002, 0.002, 0.002) if night else (0.08, 0.08, 0.06),
        })
        renderer.release()
        self.ctx.copy_framebuffer(self.resolve, self.target)
        data = self.resolve.read(components=3)
        return Image.frombytes("RGB", self.size, data).transpose(Image.FLIP_TOP_BOTTOM)

    @staticmethod
    def _view(eye, right, up, forward) -> np.ndarray:
        view = np.eye(4)
        view[0, :3], view[1, :3], view[2, :3] = right, up, -forward
        view[:3, 3] = -view[:3, :3] @ eye
        return view

    def portrait(self, models, b: Building, angle: float, night: bool = False) -> Image.Image:
        """One building from ``angle`` degrees round from its front."""
        b.center, b.rotation, b.base_height = (0.0, 0.0), 0.0, 0.0
        tall = b.height + b.above
        # Far enough back to take in its width and its height, whichever asks more.
        across = 0.62 * math.hypot(b.width, b.depth) / math.tan(math.radians(16.0 * self.size[0] / self.size[1]) * 0.8)
        reach = max(across, 0.62 * tall / math.tan(math.radians(16.0)) + 0.5 * b.depth)
        a = math.radians(angle)
        eye = (reach * math.sin(a), 0.22 * reach + 1.6, reach * math.cos(a))
        return self.shot(models, [b], eye, (0.0, 0.46 * tall, 0.0), night=night)


def _png(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _side_by_side(images: Sequence[Image.Image]) -> Image.Image:
    out = Image.new("RGB", (sum(i.width for i in images), max(i.height for i in images)))
    x = 0
    for image in images:
        out.paste(image, (x, 0))
        x += image.width
    return out


def _card(asset_id: str, meta: str, picture: str) -> str:
    safe = html.escape(asset_id, quote=True)
    return (
        f'<div class="card"><div class="pic"><img alt="{safe}" src="{picture}"></div><div class="id">{safe}</div>'
        f'<div class="meta">{html.escape(meta)}</div>'
        f'<textarea data-id="{safe}" placeholder="feedback"></textarea></div>'
    )


def _meta(models, b: Building) -> str:
    floors = 1 + int(round((b.height - b.ground_height) / b.floor_height))
    return (f"{b.width:.1f} x {b.depth:.1f} m, walls {b.height:.1f} m ({floors} floor{'s' if floors > 1 else ''}), "
            f"{MATERIALS[b.wall_material]}, {ROOFS[b.roof_material]} roof, shape {b.model} "
            f"({models[b.model].triangles} triangles), age {b.age:.2f}")


def street(studio: Studio, models, rng, night: bool = False) -> Image.Image:
    """A row of fronts either side of a street, as a town stands them."""
    buildings = []
    for side in (-1.0, 1.0):
        x = -95.0
        while x < 95.0:
            kind = str(rng.choice(["store", "store", "small", "apartment", "house", "skyscraper"], p=[0.3, 0.2, 0.2, 0.15, 0.1, 0.05]))
            b = sample(models, kind, rng)
            b.center = (x + 0.5 * b.width, side * (9.0 + 0.5 * b.depth))
            b.rotation = math.pi if side > 0 else 0.0
            buildings.append(b)
            x += b.width + float(rng.uniform(0.5, 4.0))
    old = studio.size
    return studio.shot(models, buildings, (-70.0, 9.0, 0.0), (20.0, 6.0, 0.0), fov=48.0, night=night)


def build_page(count: int = 8, seed: int = 1) -> str:
    rng = np.random.default_rng(seed)
    models = make_models(rng)
    studio = Studio()
    wide = Studio(size=(1280, 560))
    total = sum(m.triangles for m in models)
    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        f"<title>Building review</title><style>{CSS}{EXTRA_CSS}</style></head><body>",
        "<h1>Building review</h1>",
        f"<p>One scene's {len(models)} shapes ({total} triangles in all, {total // len(models)} each on average), "
        f"stood as buildings of their own size, wall, colour and windows. Each card: from the front, and from behind. "
        f"Seed {seed}.</p>",
        '<p><button onclick="copyFeedback()">Copy all feedback</button> <span id="copied"></span></p>',
    ]
    night_cards: List[str] = []
    for kind in KINDS:
        cards = []
        for k in range(count):
            b = sample(models, kind, rng, wide=kind == "store" and k % 3 == 2)
            picture = _side_by_side([studio.portrait(models, b, 28.0), studio.portrait(models, b, 208.0)])
            cards.append(_card(f"{kind}-{seed}-{k}", _meta(models, b), _png(picture)))
            if k == 0:
                night_cards.append(_card(f"{kind}-{seed}-{k}-night", "the same, at night", _png(
                    _side_by_side([studio.portrait(models, b, 28.0, night=True), studio.portrait(models, b, 208.0, night=True)]))))
        parts.append(f"<h2>{html.escape(kind.capitalize())}</h2><div class='grid long'>{''.join(cards)}</div>")
    parts.append(f"<h2>At night</h2><div class='grid long'>{''.join(night_cards)}</div>")
    parts.append("<h2>A street</h2><div class='grid long' style='grid-template-columns:1fr'>"
                 + _card(f"street-{seed}", "fronts either side of a street, by day", _png(street(wide, models, np.random.default_rng(seed + 1))))
                 + _card(f"street-{seed}-night", "the same street at night", _png(street(wide, models, np.random.default_rng(seed + 1), night=True)))
                 + "</div>")
    parts.append(f"<script>{JS}</script></body></html>")
    return "".join(parts)


def write_page(path="debug/building_review.html", count: int = 8, seed: int = 1) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_page(count, seed), encoding="utf-8")
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="debug/building_review.html")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    out = write_page(args.out, args.count, args.seed)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

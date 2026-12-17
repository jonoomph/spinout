"""Build a page of pictures of the road's details, with a feedback box under each.

    .venv/bin/python -m tools.detail_review --out debug/detail_review.html

The details: patches, sealed cracks and old lines on the pavement; how far
sign posts lean; concrete walls beside the road and down exit ramps; overhead
signs on freeways.  Every picture is drawn by the game's own renderer at mid
afternoon in dry weather, and is named ``<layout>_<seed>_<what>``.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from tools.asset_review import CSS, JS

# (layout, seed) of the worlds each section looks at.
SURFACE_WORLDS = (("country", 1), ("country", 28), ("interchange", 2), ("crossroad", 6), ("town", 2), ("country", 14))
LEAN_WORLDS = (("crossroad", 4), ("country", 7), ("interchange", 9), ("town", 2))
WALL_WORLDS = (("interchange", 2), ("interchange", 9), ("interchange", 5), ("country", 28), ("country", 1))
GANTRY_WORLDS = (("interchange", 2), ("interchange", 9), ("interchange", 5), ("country", 28), ("country", 1))
SIZE = (1100, 620)
EXTRA_CSS = """
.grid.road{grid-template-columns:repeat(auto-fill,minmax(440px,1fr))}
.grid.road .pic{padding:0;background:none} .grid.road .pic img{border-radius:6px;width:100%}
.grid.face .pic{background:#8fa6bd}
.note{color:#555;margin:2px 0 10px;max-width:900px}
"""


def _uri(image: Image.Image, width: int = 880) -> str:
    image = image.convert("RGB")
    if image.width > width:
        image = image.resize((width, round(image.height * width / image.width)), Image.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=84, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _card(name: str, image: Image.Image, meta: str = "") -> str:
    safe = html.escape(name, quote=True)
    meta = f'<div class="meta">{html.escape(meta)}</div>' if meta else ""
    return (f'<div class="card"><div class="pic"><img alt="{safe}" src="{_uri(image)}"></div>'
            f'<div class="id">{safe}</div>{meta}'
            f'<textarea data-id="{safe}" placeholder="feedback"></textarea></div>')


class Game:
    """One world in the game's renderer, to take pictures of from anywhere."""

    def __init__(self, template: str, seed: int):
        from src.sim.environment import Environment

        self.name = f"{template}_{seed}"
        self.env = Environment(
            {"seed": seed, "world": template, "weather": "dry", "precipitation": "none", "sun_time_hours": 14.5,
             "realtime": False, "width": SIZE[0], "height": SIZE[1], "traffic": None},
            mode="eval",
        )
        self.env.reset(seed=seed)
        self.env.init_renderer()
        self.env.step(None, [])
        self.world = self.env.world

    def shot(self, eye, target, fov: float = 62.0) -> Image.Image:
        eye, target = np.asarray(eye, dtype=float), np.asarray(target, dtype=float)
        forward = target - eye
        forward /= np.linalg.norm(forward)
        # The game's world is left-handed: right is up x forward.
        right = np.cross([0.0, 1.0, 0.0], forward)
        right /= np.linalg.norm(right)
        up = np.cross(forward, right)
        return Image.fromarray(self.env.render_camera(eye, forward, right, up, size=SIZE, fov_deg=fov, onboard=True))

    def on_road(self, b, s: float, offset: float, height: float) -> np.ndarray:
        s = float(np.clip(s, 1.0, b.edge.length - 1.0))
        x, z = b.edge.offset_point(s, offset)
        return np.array([x, b.height_at(s) + height, z])

    def close(self) -> None:
        close = getattr(self.env, "close", None)
        if close is not None:
            close()


def _driving_offset(world, b, direction: int = 1) -> float:
    """Offset of the middle of a lane going ``direction`` on ``b``."""
    from src.sim.roads.route import travel_lanes

    lanes = travel_lanes(b.edge.spec, direction, world.convention)
    return direction * float(sorted(lanes, key=abs)[len(lanes) // 2])


def surface_cards(game: Game, most: int = 4):
    """Where the pavement has the most on it: from the driver's seat, and from above."""
    world = game.world
    marks = world.road_vertices()["marks"].reshape(-1, 7)[::3, :3]
    cards = []
    if not len(marks):
        return cards
    found = []
    for b in world.built.edges.values():
        if b.edge.length < 120.0:
            continue
        for s in np.arange(20.0, b.edge.length - 70.0, 20.0):
            centre = b.edge.point_at(s + 28.0)
            near = np.hypot(marks[:, 0] - centre[0], marks[:, 2] - centre[1]) < 26.0
            found.append((int(near.sum()), b.edge.id, float(s)))
    found.sort(reverse=True)
    chosen = []
    for count, edge_id, s in found:
        if count < 20 or len(chosen) == most:
            break
        if all(e != edge_id or abs(s - t) > 110.0 for e, t in chosen):
            chosen.append((edge_id, s))
    for k, (edge_id, s) in enumerate(chosen):
        b = world.built.edges[edge_id]
        lane = _driving_offset(world, b)
        cards.append(_card(f"{game.name}_surface{k}_driver", game.shot(game.on_road(b, s, lane, 1.35), game.on_road(b, s + 30.0, lane, 0.3)),
                           f"{b.edge.name}, {s:.0f} m along"))
        cards.append(_card(f"{game.name}_surface{k}_above", game.shot(game.on_road(b, s - 6.0, 0.0, 15.0), game.on_road(b, s + 30.0, 0.0, 0.0)),
                           f"{b.edge.name}, {s:.0f} m along, from 15 m up"))
    return cards


def lean_cards(game: Game, most: int = 8):
    """Signs face on, so a lean shows against the picture's own edges."""
    world = game.world
    signs = [s for s in world.furniture.signs if not s.overhead]
    rng = np.random.default_rng(5)
    order = rng.permutation(len(signs))[:most]
    cards = []
    for k in sorted(order):
        sign = signs[int(k)]
        quad = sign.verts.reshape(6, 5)[:, :3].astype(float)
        right = quad[1] - quad[0]
        right /= np.linalg.norm(right)
        travel = np.array([-right[2], 0.0, right[0]])
        centre = np.asarray(sign.position, dtype=float)
        # Low enough to see where the post meets the ground, and far enough back for the whole sign.
        target = centre - np.array([0.0, 0.9, 0.0])
        eye = target - travel * (7.0 + 2.0 * max(sign.size)) + np.array([0.0, 0.2, 0.0])
        up = quad[2] - quad[0]
        lean = math.degrees(math.acos(float(np.clip(up[1] / np.linalg.norm(up), -1.0, 1.0))))
        cards.append(_card(f"{game.name}_sign{int(k)}_{sign.kind}", game.shot(eye, target, fov=50.0), f"{lean:.1f} degrees from upright"))
    return cards


def wall_cards(game: Game, most: int = 5):
    world = game.world
    cards = []
    ramps = {}
    for wall in world.walls:
        if wall.kind == "ramp":
            ramps.setdefault(wall.edge, []).append(wall)
    for edge_id, walls in ramps.items():
        b = world.built.edges[edge_id]
        lo, hi = min(w.start_s for w in walls), max(w.end_s for w in walls)
        inner = max(w.start_s for w in walls)
        label = f"{b.edge.name} {edge_id}: walls from {lo:.0f} m to {hi:.0f} m of {b.edge.length:.0f} m"
        views = (
            ("enter", lo - 22.0, lo + 25.0, 1.35, 0.6),
            ("corridor", inner + 12.0, inner + 55.0, 1.35, 0.6),
            ("end", hi - 55.0, hi + 5.0, 1.35, 0.6),
        )
        for what, s_eye, s_to, up, to_up in views:
            cards.append(_card(f"{game.name}_ramp{edge_id}_{what}",
                               game.shot(game.on_road(b, s_eye, 0.0, up), game.on_road(b, s_to, 0.0, to_up)), label))
        mid = 0.5 * (lo + hi)
        left = b.edge.left_at(mid)
        eye = game.on_road(b, mid, 0.0, 0.0) + np.array([left[0] * 55.0, 42.0, left[1] * 55.0])
        cards.append(_card(f"{game.name}_ramp{edge_id}_above", game.shot(eye, game.on_road(b, mid, 0.0, 0.0), fov=75.0), label))
    shown = 0
    for k, wall in enumerate(world.walls):
        if wall.kind == "ramp" or shown == most:
            continue
        shown += 1
        b = world.built.edges[wall.edge]
        direction = 1 if wall.side * world.convention.side_sign > 0 else -1
        lane = _driving_offset(world, b, direction)
        start, end = (wall.start_s, wall.end_s) if direction > 0 else (wall.end_s, wall.start_s)
        label = (f"{wall.kind} wall on {b.edge.name}, {wall.start_s:.0f} m to {wall.end_s:.0f} m, "
                 f"{wall.height:.2f} m high")
        cards.append(_card(f"{game.name}_wall{k}_{wall.kind}_approach",
                           game.shot(game.on_road(b, start - direction * 28.0, lane, 1.35), game.on_road(b, start + direction * 18.0, wall.side * (wall.offset - 2.0), 0.5)),
                           label))
        mid = 0.5 * (start + end)
        cards.append(_card(f"{game.name}_wall{k}_{wall.kind}_beside",
                           game.shot(game.on_road(b, mid - direction * 14.0, wall.side * (wall.offset - 5.5), 2.2), game.on_road(b, mid + direction * 4.0, wall.side * wall.offset, 0.4)),
                           label))
    return cards


def gantry_cards(game: Game):
    """Each gantry as traffic meets it, from either direction."""
    world = game.world
    overhead = [s for s in world.furniture.signs if s.overhead]
    cards = []
    highway = [b for b in world.built.edges.values() if b.edge.spec.road_class == "highway"]
    if not overhead or not highway:
        return cards
    b = max(highway, key=lambda e: e.edge.length)
    groups = {}
    for sign in overhead:
        s, offset = b.edge.locate((sign.position[0], sign.position[2]))
        quad = sign.verts.reshape(6, 5)[:, :3].astype(float)
        right = quad[1] - quad[0]
        travel = np.array([-right[2], right[0]])
        direction = 1 if float(travel @ b.edge.direction_at(s)) > 0.0 else -1
        key = next((k for k in groups if abs(k - s) < 20.0), float(s))
        groups.setdefault(key, []).append((float(s), direction, sign))
    for k, key in enumerate(sorted(groups)):
        members = groups[key]
        s = float(np.mean([m[0] for m in members]))
        for direction in sorted({m[1] for m in members}, reverse=True):
            lane = _driving_offset(world, b, direction)
            kinds = "+".join(sorted(m[2].kind.replace("overhead_", "") for m in members if m[1] == direction))
            for what, back in (("far", 95.0), ("near", 38.0)):
                cards.append(_card(
                    f"{game.name}_gantry{k}_{'with' if direction > 0 else 'against'}_{what}",
                    game.shot(game.on_road(b, s - direction * back, lane, 1.4), game.on_road(b, s, lane, 5.2 if what == "near" else 3.6), fov=58.0),
                    f"{s:.0f} m along the {b.edge.spec.lanes}-lane {b.edge.name}; signs: {kinds}",
                ))
        left = b.edge.left_at(s)
        eye = game.on_road(b, s - 34.0, 0.0, 0.0) + np.array([left[0] * 30.0, 16.0, left[1] * 30.0])
        cards.append(_card(f"{game.name}_gantry{k}_side", game.shot(eye, game.on_road(b, s, 0.0, 4.5), fov=62.0), "the structure"))
    return cards


def face_cards():
    """The overhead signs' faces on their own."""
    from src.sim.signs import build as signs

    cards = []
    for kind in ("overhead_guide", "overhead_exit", "overhead_distance"):
        for seed in range(4):
            text = signs.overhead_text(kind, seed, lanes=2 + seed % 2, exit_only=seed % 2 == 0)
            cards.append(_card(f"{kind}_{seed}", signs.generate_sign(kind, seed=seed, text=text), text))
    return cards


HOLE_WORLDS = (("country", 1), ("country", 3), ("country", 5), ("crossroad", 2), ("town", 2), ("country", 14))
HOLE_SORTS = ("dip", "pit", "patch", "hole", "big", "cut", "crater", "manhole", "coned")


def hole_cards(game: Game, done=set()):
    """One of each kind of pothole (``roads.plan.POTHOLE_KINDS``), a manhole cover and a coned
    hole, the first found in any world: from 4 m back at a driver's eye, and from just above."""
    cards = []
    for b in game.world.built.edges.values():
        for f in b.features or ():
            sort = "coned" if f.get("cones") else ("manhole" if f["kind"] == "manhole" and f.get("pattern")
                                                     else f.get("sort"))
            if sort not in HOLE_SORTS or sort in done or not 10.0 < f["s"] < b.edge.length - 10.0:
                continue
            done.add(sort)
            s, off = float(f["s"]), float(f["offset"])
            what = (f"{sort}: {f['length']:.2f} x {f['width']:.2f} m, {100 * f['height']:+.1f} cm, "
                    f"edge {f.get('edge', 1):.2f}, shape {f.get('shape', 2):.1f}")
            cards.append(_card(f"{game.name}_hole_{sort}_driver",
                               game.shot(game.on_road(b, s - 5.0, off + 0.6, 1.3), game.on_road(b, s, off, 0.0), 50.0), what))
            cards.append(_card(f"{game.name}_hole_{sort}_above",
                               game.shot(game.on_road(b, s - 2.5, off, 3.2), game.on_road(b, s, off, 0.0), 45.0), what))
    return cards


SECTIONS = (
    ("Potholes and covers", HOLE_WORLDS, hole_cards,
     "One of each kind: a shallow dip, a hole smaller than a tyre (rolled over), a raised patch, the ordinary "
     "ragged pothole, a big sharp one, a square saw cut, a crater most of a lane wide (very rare), a manhole "
     "cover, and a hole somebody has coned. From a driver's eye 5 m back, and from just above."),
    ("Road surface", SURFACE_WORLDS, surface_cards,
     "Patches from a square metre to a lane relaid for up to a quarter of a mile (one lane, one direction or every "
     "lane), utility cuts, cracks sealed with tar, and old lane lines beside the real ones: faded, or painted over "
     "in black. Each road has its own age, so some are clean."),
    ("Sign posts", LEAN_WORLDS, lean_cards,
     "Each sign seen square on from the road. Country signs lean a few degrees and the odd one has been knocked "
     "well over; town signs are nearly upright, though never perfectly."),
    ("Concrete walls", WALL_WORLDS, wall_cards,
     "Exit ramps walled on both sides from the gore until just before the stop line, sections of wall along the "
     "road's edge, and walls carrying a bridge's parapet on along the road. Hitting one ends the drive."),
    ("Overhead signs", GANTRY_WORLDS, gantry_cards,
     "On freeways of four lanes or more: before each exit and every few hundred metres between. Three structures "
     "(box truss, single tube, cantilever) and three signs (route and place with lane arrows, exit, distances)."),
)


def render_sections(out_dir: Path, only=None) -> None:
    """Draw every section's pictures and write each section's cards to ``out_dir`` (run in its own process)."""
    os.environ["SDL_VIDEODRIVER"] = "offscreen"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ["VISUALIZE"] = "1"
    import pygame

    pygame.init()
    games = {}
    for k, (title, worlds, cards_of, _) in enumerate(SECTIONS):
        if only and title not in only:
            continue
        parts = []
        for template, seed in worlds:
            game = games.get((template, seed))
            if game is None:
                game = games[(template, seed)] = Game(template, seed)
            cards = cards_of(game)
            if cards:
                parts.append(f"<h3>{html.escape(template)}, seed {seed}</h3><div class='grid road'>{''.join(cards)}</div>")
            print(f"{title}: {template} {seed}: {len(cards)} pictures", flush=True)
        (out_dir / f"section{k}.html").write_text("".join(parts), encoding="utf-8")


def build_page(sections_dir: Path) -> str:
    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>Road detail review</title><style>{CSS}{EXTRA_CSS}</style></head><body>",
        "<h1>Road detail review</h1>",
        "<div class='top'><p>Type feedback under any picture, then copy it all. Every picture is from the game's own "
        "renderer, mid afternoon, dry, with no traffic.</p>",
        "<textarea id='general' placeholder='General notes' style='height:70px'></textarea>",
        "<p><button type='button' onclick='copyAll()'>Copy all feedback</button><span id='status'></span></p>",
        "<textarea id='out' readonly></textarea></div>",
    ]
    for k, (title, _, _, note) in enumerate(SECTIONS):
        path = sections_dir / f"section{k}.html"
        body = path.read_text(encoding="utf-8") if path.exists() else ""
        parts.append(f"<h2>{html.escape(title)}</h2><p class='note'>{html.escape(note)}</p>")
        parts.append(body or "<p class='note'>No pictures: the game could not draw without a window here.</p>")
        if title == "Overhead signs":
            parts.append(f"<h3>The faces</h3><div class='grid wide face'>{''.join(face_cards())}</div>")
    parts.append(f"<script>{JS}</script></body></html>")
    return "".join(parts)


def main(argv=None) -> None:
    import subprocess
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="debug/detail_review.html")
    parser.add_argument("--only", action="append", help="draw only this section (by title); may be repeated")
    parser.add_argument("--render", metavar="DIR", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.render:
        render_sections(Path(args.render), args.only)
        return
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        command = [sys.executable, "-m", "tools.detail_review", "--render", scratch]
        for title in args.only or ():
            command += ["--only", title]
        done = subprocess.run(command)
        if done.returncode != 0:
            print("Some pictures are missing: the renderer stopped early.")
        out.write_text(build_page(Path(scratch)), encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

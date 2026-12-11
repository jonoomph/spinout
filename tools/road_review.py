"""Build a page of road pictures with a feedback box under each.

    python -m tools.road_review --out debug/road_review.html

Each picture is named ``<layout>_<seed>_<view>``; any of them can be drawn
again, larger, with ``python -m tools.road_preview --template <layout> --seed <seed>``.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from tools.asset_review import CSS, JS
from tools.road_preview import Scene

# Worlds that between them show every feature: (layout, seed, what to look for).
WORLDS = (
    ("country", 28, "Winding road over a ridge: two bridges and a tunnel."),
    ("crossroad", 4, "A side road crossing the main road, with a turn each way."),
    ("crossroad", 6, "Stop-sign crossing."),
    ("interchange", 2, "Highway over a cross road, with exit and entry ramps and signals."),
    ("interchange", 9, "Highway interchange with stop signs at the ramp ends."),
    ("town", 2, "Town grid: signals, all-way stops, sidewalks, street lamps and trees."),
    ("country", 14, "Roadworks: a lane closed off with cones and barrels; the route moves over before it."),
)
# The real game renderer (sky, clouds, sign faces, lighting): (layout, seed, steps before the picture).
GAME_SHOTS = (
    ("country", 28, 200), ("country", 1, 1500), ("crossroad", 4, 300),
    ("interchange", 2, 240), ("interchange", 2, 1400), ("town", 2, 240), ("town", 2, 1500),
)
MAX_JUNCTIONS = 3
EXTRA_CSS = """
.grid.road{grid-template-columns:repeat(auto-fill,minmax(440px,1fr))}
.grid.road .pic{padding:0;background:none} .grid.road .pic img{border-radius:6px;width:100%}
.note{color:#555;margin:2px 0 10px}
"""


def _jpeg_uri(path, width: int = 880) -> str:
    image = Image.open(path).convert("RGB")
    if image.width > width:
        image = image.resize((width, round(image.height * width / image.width)), Image.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=82, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _wanted(views):
    """The overview, a few junctions and every bridge and tunnel."""
    junctions = []
    for name, eye, target in views:
        if name.startswith("junction"):
            number = name.split("_")[0]
            if number not in junctions:
                if len(junctions) == MAX_JUNCTIONS:
                    continue
                junctions.append(number)
        yield name, eye, target


def world_cards(template: str, seed: int, scratch: Path):
    from src.sim.roads.world import build_world

    world = build_world(np.random.default_rng(seed), template=template)
    scene = Scene(world)
    route = world.route
    turns = ", ".join(m["kind"] for m in route.maneuvers) or "none"
    stops = ", ".join(s["kind"] for s in route.stops[:-1]) or "none"
    summary = f"Route {route.length:.0f} m; turns: {turns}; stops: {stops}."
    cards = []
    for name, eye, target in _wanted(world.viewpoints()):
        asset_id = f"{template}_{seed}_{name}"
        path = scene.render(eye, target, scratch / f"{asset_id}.png")
        safe = html.escape(asset_id, quote=True)
        cards.append(
            f'<div class="card"><div class="pic"><img alt="{safe}" src="{_jpeg_uri(path)}"></div>'
            f'<div class="id">{safe}</div>'
            f'<textarea data-id="{safe}" placeholder="feedback"></textarea></div>'
        )
    scene.ctx.release()
    return summary, cards


def _game_shots_main(out_dir: str) -> None:
    """Draw GAME_SHOTS with the game's own renderer, without a window (run in its own process)."""
    import os

    os.environ["SDL_VIDEODRIVER"] = "offscreen"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ["VISUALIZE"] = "1"
    import moderngl
    import pygame

    from src.controllers.pid import PIDDriveController
    from src.sim.environment import Environment

    pygame.init()
    for template, seed, steps in GAME_SHOTS:
        env = Environment(
            {"seed": seed, "world": template, "weather": "dry", "realtime": False, "width": 1100, "height": 660},
            mode="eval",
        )
        env.reset(seed=seed)
        env.init_renderer()
        controller = PIDDriveController()
        controller.attach(env)
        env.attach_controller(controller)
        controller.enable()
        for _ in range(steps):
            env.step(None, [])
        ctx = moderngl.get_context()
        data = ctx.screen.read((0, 0, env.width, env.height), components=3)
        image = Image.frombytes("RGB", (env.width, env.height), data).transpose(Image.FLIP_TOP_BOTTOM)
        image.save(Path(out_dir) / f"game_{template}_{seed}_step{steps}.png")


def game_cards(scratch: Path):
    """Cards of in-game pictures; empty if the game cannot draw without a window here."""
    import subprocess
    import sys

    out = scratch / "game"
    out.mkdir(exist_ok=True)
    done = subprocess.run(
        [sys.executable, "-m", "tools.road_review", "--game-shots", str(out)],
        capture_output=True, text=True,
    )
    if done.returncode != 0:
        print("In-game pictures skipped:", done.stderr.strip().splitlines()[-1:] or "unknown error")
    cards = []
    for template, seed, steps in GAME_SHOTS:
        path = out / f"game_{template}_{seed}_step{steps}.png"
        if not path.exists():
            continue
        safe = html.escape(path.stem, quote=True)
        cards.append(
            f'<div class="card"><div class="pic"><img alt="{safe}" src="{_jpeg_uri(path)}"></div>'
            f'<div class="id">{safe}</div>'
            f'<textarea data-id="{safe}" placeholder="feedback"></textarea></div>'
        )
    return cards


def build_page(worlds=WORLDS) -> str:
    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>Road review</title><style>{CSS}{EXTRA_CSS}</style></head><body>",
        "<h1>Road review</h1>",
        "<div class='top'><p>Type feedback under any picture, then copy it all. These are plain preview "
        "renders: sign faces and signal lamps show as plain panels here, and the sky is flat; the first section is from the game itself.</p>",
        "<textarea id='general' placeholder='General notes' style='height:70px'></textarea>",
        "<p><button type='button' onclick='copyAll()'>Copy all feedback</button><span id='status'></span></p>",
        "<textarea id='out' readonly></textarea></div>",
    ]
    with tempfile.TemporaryDirectory() as scratch:
        cards = game_cards(Path(scratch))
        if cards:
            parts.append("<h2>In the game</h2>")
            parts.append(
                "<p class='note'>Frames from the game itself partway through a drive: sky and drifting clouds, "
                "lighting, sign faces, the green driving line. Time of day and weather follow the seed.</p>"
            )
            parts.append(f"<div class='grid road'>{''.join(cards)}</div>")
        for template, seed, note in worlds:
            summary, cards = world_cards(template, seed, Path(scratch))
            parts.append(f"<h2>{html.escape(template)}, seed {seed}</h2>")
            parts.append(f"<p class='note'>{html.escape(note)} {html.escape(summary)}</p>")
            parts.append(f"<div class='grid road'>{''.join(cards)}</div>")
    parts.append(f"<script>{JS}</script></body></html>")
    return "".join(parts)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="debug/road_review.html")
    parser.add_argument("--game-shots", metavar="DIR", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.game_shots:
        _game_shots_main(args.game_shots)
        return
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_page(), encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

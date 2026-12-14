"""Build a page showing how the world is lit through the day, with a feedback box under each picture.

    .venv/bin/python -m tools.lighting_review --out debug/lighting_review.html

The same few views at each time of day, drawn by the game's own renderer:
signs seen from the driver's seat with the headlights off and on, an overhead
sign, a town street and open country.  ``--save DIR`` keeps the pictures as
files instead; ``--before DIR`` puts an earlier set beside the new one.
"""

from __future__ import annotations

import argparse
import html
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from tools.asset_review import CSS, JS
from tools.detail_review import EXTRA_CSS, Game, _driving_offset, _uri

TIMES = ((6.3, "dawn"), (7.5, "early morning"), (10.0, "morning"), (13.0, "midday"), (16.5, "late afternoon"),
         (17.7, "sunset"), (18.4, "dusk"), (22.0, "night"))
PAIR_CSS = """
.pair{display:flex;gap:4px} .pair figure{margin:0;flex:1;min-width:0} .pair img{width:100%;border-radius:6px;display:block}
.pair figcaption{font-size:11px;color:#666;text-align:center}
.grid.light{grid-template-columns:repeat(auto-fill,minmax(520px,1fr))}
"""


def _headlights_at_camera(game: Game, on: bool):
    """Make the car's headlights shine from wherever the picture is taken, or switch them off.

    Returns a function that takes a picture: ``shot(eye, target, fov)``.
    """
    scene = game.env.render_ctx
    real = scene.set_headlights

    def shot(eye, target, fov=62.0):
        eye, target = np.asarray(eye, dtype=float), np.asarray(target, dtype=float)
        forward = target - eye
        forward[1] = 0.0
        forward /= np.linalg.norm(forward)
        right = np.array([forward[2], 0.0, -forward[0]])
        beam = forward * np.cos(np.radians(3.0)) - np.array([0.0, np.sin(np.radians(3.0)), 0.0])
        low = eye - np.array([0.0, 0.65, 0.0]) + forward * 1.8

        def placed(_left, _right, _direction, intensity=1.6, range_m=28.0):
            real(low - right * 0.7, low + right * 0.7, beam, intensity=intensity if on else 0.0, range_m=range_m)

        scene.set_headlights = placed
        game.env.headlights = True if on else False
        try:
            return game.shot(eye, target, fov)
        finally:
            scene.set_headlights = real
            game.env.headlights = "auto"

    return shot


def _signs_facing(world, count: int = 2):
    """A few roadside signs that face different ways, so one is in the sun when another is not."""
    chosen = []
    for sign in world.furniture.signs:
        if sign.overhead or sign.kind not in ("speed_limit", "stop", "warn_cross", "warn_tee", "warn_signal_ahead", "warn_stop_ahead"):
            continue
        quad = sign.verts.reshape(6, 5)[:, :3].astype(float)
        right = quad[1] - quad[0]
        right /= np.linalg.norm(right)
        travel = np.array([-right[2], 0.0, right[0]])
        if all(float(travel @ t) < 0.2 for _, t in chosen):
            chosen.append((sign, travel))
        if len(chosen) == count:
            break
    return chosen


def views(game: Game):
    """``(name, note, take)`` for each view of this world; ``take(headlights)`` gives the picture."""
    world = game.world
    out = []
    template = world.network.template
    for k, (sign, travel) in enumerate(_signs_facing(world) if template != "interchange" else []):
        centre = np.asarray(sign.position, dtype=float)
        for label, back in (("near", 11.0), ("far", 30.0)):
            eye = centre - travel * back - np.array([0.0, centre[1] - sign.position[1] + 0.9, 0.0])
            eye += np.array([travel[2], 0.0, -travel[0]]) * -2.2          # from the lane, not the verge
            out.append((f"sign{k}_{sign.kind}_{label}", f"a {sign.kind.replace('_', ' ')} sign {back:.0f} m ahead",
                        lambda on, eye=eye, centre=centre: _headlights_at_camera(game, on)(eye, centre - np.array([0.0, 0.5, 0.0]), 50.0), True))
    highway = [b for b in world.built.edges.values() if b.edge.spec.road_class == "highway"]
    overhead = [s for s in world.furniture.signs if s.overhead]
    if highway and overhead:
        b = max(highway, key=lambda e: e.edge.length)
        sign = overhead[len(overhead) // 2]
        s, _ = b.edge.locate((sign.position[0], sign.position[2]))
        quad = sign.verts.reshape(6, 5)[:, :3].astype(float)
        right = quad[1] - quad[0]
        direction = 1 if float(np.array([-right[2], right[0]]) @ b.edge.direction_at(s)) > 0.0 else -1
        lane = _driving_offset(world, b, direction)
        for label, back in (("near", 34.0), ("far", 85.0)):
            eye, to = game.on_road(b, s - direction * back, lane, 1.4), game.on_road(b, s, lane, 5.0 if back < 50 else 3.4)
            out.append((f"overhead_{label}", f"an overhead sign {back:.0f} m ahead",
                        lambda on, eye=eye, to=to: _headlights_at_camera(game, on)(eye, to, 58.0), True))
    b = max(world.built.edges.values(), key=lambda e: e.edge.length)
    lane = _driving_offset(world, b)
    s = 0.45 * b.edge.length
    eye, to = game.on_road(b, s, lane, 1.4), game.on_road(b, s + 40.0, lane, 0.8)
    out.append(("road_driver", "from the driver's seat", lambda on, eye=eye, to=to: _headlights_at_camera(game, on)(eye, to, 62.0), True))
    eye, to = game.on_road(b, s - 20.0, lane + 9.0, 9.0), game.on_road(b, s + 45.0, 0.0, 0.0)
    out.append(("road_above", "from above the road", lambda on, eye=eye, to=to: game.shot(eye, to, 70.0), False))
    return out


WORLDS = (("crossroad", 4), ("interchange", 2), ("town", 2))

# Sixteen days' skies over the same spot.
VARIETY = 16
VARIETY_TIMES = ((13.0, "midday"), (17.5, "before sunset"), (18.0, "sunset"), (18.35, "dusk"), (23.0, "night"))


def render_variety(out_dir: Path) -> None:
    """Many different days' skies over one country spot, and a few over a town."""
    os.environ["SDL_VIDEODRIVER"] = "offscreen"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ["VISUALIZE"] = "1"
    import pygame

    from src.sim.sky import sample_look

    pygame.init()
    lines = []
    for (template, seed), days in ((("country", 3), VARIETY), (("town", 2), 4)):
        game = Game(template, seed)
        env, scene = game.env, game.env.render_ctx
        b = max(game.world.built.edges.values(), key=lambda e: e.edge.length)
        eye = game.on_road(b, 0.45 * b.edge.length, _driving_offset(game.world, b), 3.0)
        for day in range(days):
            look = scene.sky_look = sample_look(np.random.default_rng([day, 99]))
            scene._sky_overcast = look.cover
            about = (f"{look.palette} sunset, cloud {look.cover:.0%}, cirrus {look.cirrus:.0%}, haze x{look.haze:.1f}, "
                     f"moon {look.moon:.0%}, stars {look.stars:.0%}")
            for hour, when in VARIETY_TIMES:
                scene.set_sun_time_hours(hour)
                scene.setup_weather("dry", env.terrain_type, env.road_type, "none", 0.0)
                night = hour > 20.0
                # By day and at sunset look at the sun; at night turn from the moon to the stars.
                sun = np.array([scene.light_dir[0], 0.0, scene.light_dir[2]], dtype=float)
                sun /= max(np.linalg.norm(sun), 1e-6)
                look_at = np.array([sun[2], 0.0, -sun[0]]) if night else sun
                stem = f"{game.name}_day{day:02d}_{hour:05.2f}"
                game.shot(eye, eye + look_at * 50.0 + np.array([0.0, 22.0 if night else 13.0, 0.0]), 75.0).save(
                    out_dir / f"{stem}.jpg", quality=88)
                lines.append(f"{stem}\t{game.name}, day {day + 1}: {about}\t{when}\t")
        print(f"{game.name}: done", flush=True)
    (out_dir / "index.tsv").write_text("\n".join(lines), encoding="utf-8")


def render_glare(out_dir: Path) -> None:
    """Looking into a low sun with the glare off (in ``out_dir/off``) and on, over country and town."""
    os.environ["SDL_VIDEODRIVER"] = "offscreen"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ["VISUALIZE"] = "1"
    import pygame

    from src.sim.sky import sample_look

    pygame.init()
    (out_dir / "off").mkdir(exist_ok=True)
    lines = []
    for template, seed in (("country", 3), ("town", 2)):
        game = Game(template, seed)
        env, scene = game.env, game.env.render_ctx
        b = max(game.world.built.edges.values(), key=lambda e: e.edge.length)
        eye = game.on_road(b, 0.45 * b.edge.length, _driving_offset(game.world, b), 1.4)
        for day in (1, 4, 9, 5):
            look = scene.sky_look = sample_look(np.random.default_rng([day, 99]))
            scene._sky_overcast = look.cover
            for hour, when in ((7.0, "early morning"), (16.3, "late afternoon"), (17.4, "before sunset"), (17.8, "sunset")):
                scene.set_sun_time_hours(hour)
                scene.setup_weather("dry", env.terrain_type, env.road_type, "none", 0.0)
                sun = np.array([scene.light_dir[0], 0.0, scene.light_dir[2]], dtype=float)
                sun /= max(np.linalg.norm(sun), 1e-6)
                side = np.array([sun[2], 0.0, -sun[0]])
                for turn, note in ((0.25, "the sun ahead"), (1.1, "the sun off to one side")):
                    stem = f"{game.name}_day{day:02d}_{hour:04.1f}_{int(turn * 100):03d}"
                    for on in (False, True):
                        env.sun_glare = on
                        game.shot(eye, eye + (sun + turn * side) * 50.0 + np.array([0.0, 7.0, 0.0]), 62.0).save(
                            (out_dir if on else out_dir / "off") / f"{stem}.jpg", quality=88)
                    lines.append(f"{stem}\t{game.name}, {look.palette} sky, cloud {look.cover:.0%}: {note}\t{when}\t")
        print(f"{game.name}: done", flush=True)
    (out_dir / "index.tsv").write_text("\n".join(lines), encoding="utf-8")

# Sunrise and sunset, close up: the sky and the haze in each kind of weather.
SKY_TIMES = ((5.5, "before dawn"), (6.0, "sunrise"), (6.5, "just after sunrise"), (7.2, "early morning"),
             (17.0, "late afternoon"), (17.6, "just before sunset"), (18.0, "sunset"), (18.4, "dusk"), (19.0, "last light"))
SKY_WEATHER = (("clear", "dry", "none", 0.0), ("damp and misty", "wet", "none", 0.0), ("heavy rain", "wet", "rain", 1.0))
SKY_WORLDS = (("crossroad", 4), ("town", 2))


def render_sky(out_dir: Path) -> None:
    """Sunrise and sunset in each kind of weather, looking towards the sun, away from it and along the road."""
    os.environ["SDL_VIDEODRIVER"] = "offscreen"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ["VISUALIZE"] = "1"
    import pygame

    pygame.init()
    lines = []
    for template, seed in SKY_WORLDS:
        game = Game(template, seed)
        env, scene = game.env, game.env.render_ctx
        b = max(game.world.built.edges.values(), key=lambda e: e.edge.length)
        lane = _driving_offset(game.world, b)
        s = 0.45 * b.edge.length
        eye = game.on_road(b, s, lane, 1.5)
        ahead = game.on_road(b, s + 40.0, lane, 1.0)
        for sky, weather, precipitation, strength in SKY_WEATHER:
            for hour, when in SKY_TIMES:
                scene.set_sun_time_hours(hour)
                scene.setup_weather(weather, env.terrain_type, env.road_type, precipitation, strength)
                sun = np.array([scene.light_dir[0], 0.0, scene.light_dir[2]], dtype=float)
                sun /= max(np.linalg.norm(sun), 1e-6)
                high = eye + np.array([0.0, 1.5, 0.0])
                for name, note, take in (
                    ("to_sun", "looking towards the sun", lambda: game.shot(high, high + sun * 50.0 + np.array([0.0, 6.0, 0.0]), 70.0)),
                    ("from_sun", "looking away from the sun", lambda: game.shot(high, high - sun * 50.0 + np.array([0.0, 6.0, 0.0]), 70.0)),
                    ("road", "along the road, headlights as the game sets them", lambda: game.shot(eye, ahead, 62.0)),
                ):
                    stem = f"{game.name}_{weather}_{precipitation}_{name}_{hour:04.1f}"
                    take().save(out_dir / f"{stem}.jpg", quality=88)
                    lines.append(f"{stem}\t{game.name}, {sky}: {note}\t{when}, {int(hour):02d}:{int(round(hour % 1 * 60)):02d}\t")
        print(f"{game.name}: done", flush=True)
    (out_dir / "index.tsv").write_text("\n".join(lines), encoding="utf-8")


def render(out_dir: Path) -> None:
    """Draw every view at every time of day into ``out_dir`` (run in its own process)."""
    os.environ["SDL_VIDEODRIVER"] = "offscreen"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ["VISUALIZE"] = "1"
    import pygame

    pygame.init()
    lines = []
    for template, seed in WORLDS:
        game = Game(template, seed)
        scene = game.env.render_ctx
        for name, note, take, lit in views(game):
            for hour, when in TIMES:
                scene.set_sun_time_hours(hour)
                for on in ((False, True) if lit else (None,)):
                    tag = "" if on is None else ("_lights" if on else "_dark")
                    stem = f"{game.name}_{name}_{hour:04.1f}{tag}"
                    take(bool(on)).save(out_dir / f"{stem}.jpg", quality=88)
                    lines.append(f"{stem}\t{game.name} {note}\t{when}, {int(hour):02d}:{int(round(hour % 1 * 60)):02d}"
                                 f"\t{'' if on is None else ('headlights on' if on else 'headlights off')}")
        print(f"{game.name}: done", flush=True)
    (out_dir / "index.tsv").write_text("\n".join(lines), encoding="utf-8")


def build_page(now: Path, before: Path | None) -> str:
    rows = [line.split("\t") for line in (now / "index.tsv").read_text(encoding="utf-8").splitlines()]
    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>Lighting review</title><style>{CSS}{EXTRA_CSS}{PAIR_CSS}</style></head><body>",
        "<h1>Lighting review</h1>",
        "<div class='top'><p>The same views at each time of day, from the game's own renderer in dry weather with no "
        "traffic. Where a picture has two halves, the left is the lighting as it was and the right is as it is now. "
        "Type feedback under any picture, then copy it all.</p>",
        "<textarea id='general' placeholder='General notes' style='height:70px'></textarea>",
        "<p><button type='button' onclick='copyAll()'>Copy all feedback</button><span id='status'></span></p>",
        "<textarea id='out' readonly></textarea></div>",
    ]
    heading = None
    for stem, view, when, lights in rows:
        if view != heading:
            if heading is not None:
                parts.append("</div>")
            heading = view
            parts.append(f"<h2>{html.escape(view)}</h2><div class='grid light'>")
        figures = ""
        old = before / f"{stem}.jpg" if before is not None else None
        if old is not None and old.exists():
            figures += f"<figure><img alt='before' src='{_uri(Image.open(old), 640)}'><figcaption>before</figcaption></figure>"
        figures += (f"<figure><img alt='{html.escape(stem)}' src='{_uri(Image.open(now / f'{stem}.jpg'), 640)}'>"
                    f"<figcaption>{'now' if figures else ''}</figcaption></figure>")
        meta = html.escape(", ".join(p for p in (when, lights) if p))
        safe = html.escape(stem, quote=True)
        parts.append(f"<div class='card'><div class='pair'>{figures}</div><div class='id'>{safe}</div>"
                     f"<div class='meta'>{meta}</div><textarea data-id='{safe}' placeholder='feedback'></textarea></div>")
    parts.append("</div>" if heading is not None else "")
    parts.append(f"<script>{JS}</script></body></html>")
    return "".join(parts)


def main(argv=None) -> None:
    import subprocess
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="debug/lighting_review.html")
    parser.add_argument("--save", metavar="DIR", help="keep the pictures in DIR and write no page")
    parser.add_argument("--before", metavar="DIR", help="pictures saved earlier, to show beside the new ones")
    parser.add_argument("--sky", action="store_true", help="sunrise and sunset in clear, misty and rainy weather instead")
    parser.add_argument("--variety", action="store_true", help="many different days' skies over the same spot instead")
    parser.add_argument("--glare", action="store_true", help="looking into a low sun with the glare off and on instead")
    parser.add_argument("--render", metavar="DIR", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.render:
        (render_glare if args.glare else render_variety if args.variety else render_sky if args.sky else render)(Path(args.render))
        return
    with tempfile.TemporaryDirectory() as scratch:
        target = Path(args.save) if args.save else Path(scratch)
        target.mkdir(parents=True, exist_ok=True)
        done = subprocess.run([sys.executable, "-m", "tools.lighting_review", "--render", str(target)]
                              + (["--sky"] if args.sky else []) + (["--variety"] if args.variety else []) + (["--glare"] if args.glare else []))
        if done.returncode != 0:
            raise SystemExit("The renderer stopped early: no page written.")
        if args.save:
            print(f"Saved the pictures in {target}")
            return
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(build_page(target, Path(args.before) if args.before else None), encoding="utf-8")
        print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

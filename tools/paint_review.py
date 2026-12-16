"""Build a page of pictures of the roads' paint and edges, with a feedback box under each.

    .venv/bin/python -m tools.paint_review --out debug/paint_review.html

Which lines a road has, how a two-way road's centre is marked, how worn the
paint is, passing zones, shoulders and how they meet the ground, on every kind
of ground, stop lines and crosswalks, and a sample of roads as the game picks
their looks.  The first sections paint one look on every road (see
``paint.OVERRIDE``) so a stretch of road can be compared with itself; every
picture is drawn by the game's own renderer.
"""

from __future__ import annotations

import argparse
import html
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from tools.asset_review import CSS, JS
from tools.detail_review import EXTRA_CSS, Game, _card, _driving_offset

# Worlds searched for a stretch of each kind of road.
SEARCH = (("crossroad", 6), ("crossroad", 2), ("crossroad", 9), ("country", 28), ("country", 14), ("crossroad", 4),
          ("interchange", 2), ("interchange", 5), ("country", 1), ("crossroad", 11), ("country", 7))
NATURAL = (("crossroad", 6), ("crossroad", 2), ("country", 28), ("country", 14), ("interchange", 2), ("interchange", 5),
           ("crossroad", 9), ("town", 2))


def _describe(look) -> str:
    from src.sim.roads.paint import CONDITIONS

    name = min(CONDITIONS, key=lambda c: abs(0.5 * (c[1] + c[2]) - look.condition))[0]
    centre = "passing zones" if look.zoned else look.centre.replace("_", " then ")
    parts = [f"lines: {look.layout}", f"centre: {centre}", f"paint {name} ({look.condition:.2f})",
             f"shoulder: {look.shoulder}", f"ragged {look.ragged:.2f}"]
    if look.restripe:
        parts.append(f"re-striped {look.restripe[0]:.0f}-{look.restripe[1]:.0f} m")
    return ", ".join(parts)


class Shooter:
    """A world in the game's renderer, repainted with any look, and the views of one stretch of road."""

    def __init__(self, template: str, seed: int, **cfg):
        self.game = Game.__new__(Game)
        from src.sim.environment import Environment
        from tools.detail_review import SIZE

        self.game.name = f"{template}_{seed}"
        config = {"seed": seed, "world": template, "weather": "dry", "precipitation": "none", "sun_time_hours": 14.5,
                  "realtime": False, "width": SIZE[0], "height": SIZE[1], "traffic": None}
        config.update(cfg)
        env = Environment(config, mode="eval")
        env.reset(seed=seed)
        env.init_renderer()
        env.step(None, [])
        self.game.env, self.game.world = env, env.world
        self.env, self.world = env, env.world

    def paint(self, look=None, marks: bool = True, ground: str | None = None) -> None:
        """Repaint every road with ``look`` (None: each its own), with or without patches and cracks."""
        from src.sim.roads import paint, surface_marks

        paint.OVERRIDE = look
        real = surface_marks.build_surface_marks
        if not marks:
            surface_marks.build_surface_marks = lambda *a, **k: np.zeros((0, 7))
        try:
            if ground is not None and ground != self.env.terrain_type:
                self.env._set_surface(self.env.weather, ground)
            self.world._meshes = None
            self.env._build_road_layers()
        finally:
            surface_marks.build_surface_marks = real
            paint.OVERRIDE = None

    def shot(self, eye, target, fov: float = 62.0):
        return self.game.shot(eye, target, fov)

    def at(self, b, s, offset, height):
        return self.game.on_road(b, s, offset, height)

    def driver(self, b, s):
        lane = _driving_offset(self.world, b)
        return self.shot(self.at(b, s, lane, 1.35), self.at(b, s + 30.0, lane, 0.3))

    def above(self, b, s, up: float = 6.0, ahead: float = 10.0):
        return self.shot(self.at(b, s - 4.0, 0.0, up), self.at(b, s + ahead, 0.0, 0.0), fov=70.0)

    def close(self, b, s):
        """The centre line from just beside it."""
        return self.shot(self.at(b, s, -1.0, 1.5), self.at(b, s + 4.0, 0.0, 0.0), fov=55.0)

    def edge(self, b, s, side: float = -1.0):
        spec = b.edge.spec
        return self.shot(self.at(b, s, side * (spec.half_road - 1.2), 1.4),
                         self.at(b, s + 8.0, side * (spec.half_width + 0.3), 0.0), fov=60.0)

    def close_edge(self, b, s, side: float = -1.0):
        """The shoulder's outer edge from close by and a little above."""
        spec = b.edge.spec
        return self.shot(self.at(b, s - 2.0, side * (spec.half_road - 0.6), 2.2),
                         self.at(b, s + 3.0, side * (spec.half_width + 0.2), 0.0), fov=60.0)

    def close_game(self) -> None:
        self.game.close()


def _quiet(world, b, s: float, room: float = 45.0) -> bool:
    """Whether ``s`` on ``b`` is clear of junctions, ramps' points, spans and the road's ends."""
    from src.sim.roads.mesh import _edge_cuts

    if s < room or s > b.edge.length - room:
        return False
    for span in b.edge.spans:
        if span.start_s - room < s < span.end_s + room:
            return False
    for intervals in _edge_cuts(world.built, b).values():
        for lo, hi in intervals:
            if lo - room < s < hi + room:
                return False
    for gaps in b.line_gaps.values():
        for lo, hi, _ in gaps:
            if lo - room < s < hi + room:
                return False
    return True


def _straightish(b, s: float, ahead: float = 40.0) -> bool:
    d0, d1 = b.edge.direction_at(s), b.edge.direction_at(min(s + ahead, b.edge.length))
    return float(np.dot(d0, d1)) > 0.985


def find(want, worlds=SEARCH, longer: float = 0.0, **cfg):
    """The first world with a quiet, straightish stretch of a road ``want(spec)`` likes, at least
    ``longer`` metres long: ``(shooter, b, s)``."""
    for template, seed in worlds:
        shooter = Shooter(template, seed, **cfg)
        if shooter.env.road_type == "gravel":
            shooter.close_game()
            continue
        for b in sorted(shooter.world.built.edges.values(), key=lambda e: -e.edge.length):
            if not want(b.edge.spec) or b.edge.length < longer:
                continue
            spots = np.arange(60.0, b.edge.length - 60.0, 15.0)
            for s in spots[np.argsort(np.abs(spots - 0.5 * b.edge.length))]:     # from the middle out
                if _quiet(shooter.world, b, s) and _straightish(b, s):
                    print(f"  using {template} {seed}, road {b.edge.id} ({b.edge.spec.road_class}), {s:.0f} m", flush=True)
                    return shooter, b, float(s)
        shooter.close_game()
    return None


def rural_two_lane(spec):
    return spec.road_class == "rural" and spec.lanes == 2 and not spec.one_way and spec.sidewalk == 0.0 and spec.shoulder > 0.4


# ---------------------------------------------------------------------------
# Sections


def _base():
    from src.sim.roads.paint import Look

    return Look(layout="full", centre="double", condition=0.95, spread=0.02, width=0.12, shoulder="gravel", ragged=0.45)


def lines_cards():
    cards = []
    found = find(rural_two_lane)
    if found:
        shooter, b, s = found
        base = _base()
        shooter.paint(base, marks=False, ground="grass")
        variants = (
            ("double", replace(base, centre="double")),
            ("solid", replace(base, centre="solid")),
            ("dashed", replace(base, centre="dashed")),
            ("solid_then_dashed", replace(base, centre="solid_dashed")),
            ("dashed_then_solid", replace(base, centre="dashed_solid")),
            ("centre_only", replace(base, layout="centre")),
            ("edges_only", replace(base, layout="edges")),
            ("no_lines", replace(base, layout="none")),
        )
        for name, look in variants:
            shooter.paint(look, marks=False)
            cards.append(_card(f"lines_{name}_driver", shooter.driver(b, s), _describe(look)))
            cards.append(_card(f"lines_{name}_above", shooter.above(b, s), _describe(look)))
        shooter.close_game()
    found = find(lambda spec: spec.lanes >= 4 and not spec.one_way and spec.road_class in ("arterial", "highway"))
    if found:
        shooter, b, s = found
        base = replace(_base(), width=0.15, shoulder="paved")
        for name, look in (("multilane_full", base), ("multilane_lane_lines_only", replace(base, layout="centre")),
                           ("multilane_edges_only", replace(base, layout="edges")),
                           ("multilane_single_yellow", replace(base, centre="solid"))):
            shooter.paint(look, marks=False)
            cards.append(_card(f"lines_{name}_driver", shooter.driver(b, s), _describe(look)))
        shooter.close_game()
    found = find(lambda spec: spec.lanes % 2 == 1 and spec.lanes >= 3 and not spec.one_way)
    if found:
        shooter, b, s = found
        look = replace(_base(), width=0.13)
        shooter.paint(look, marks=False)
        cards.append(_card("lines_centre_turn_lane_driver", shooter.driver(b, s), _describe(look)))
        cards.append(_card("lines_centre_turn_lane_above", shooter.above(b, s, up=8.0), _describe(look)))
        shooter.close_game()
    return cards


def wear_cards():
    from src.sim.roads.paint import CONDITIONS

    cards = []
    found = find(rural_two_lane)
    if not found:
        return cards
    shooter, b, s = found
    spreads = {"new": 0.02, "good": 0.06, "faded": 0.10, "worn": 0.12, "ghost": 0.08}
    for name, lo, hi in CONDITIONS:
        look = replace(_base(), condition=0.5 * (lo + hi), spread=spreads[name])
        shooter.paint(look, marks=False, ground="grass")
        cards.append(_card(f"wear_{name}_driver", shooter.driver(b, s), _describe(look)))
        cards.append(_card(f"wear_{name}_above", shooter.above(b, s), _describe(look)))
        cards.append(_card(f"wear_{name}_close", shooter.close(b, s), _describe(look)))
    look = replace(_base(), condition=0.45, spread=0.12, restripe=(s + 12.0, s + 400.0))
    shooter.paint(look, marks=False)
    cards.append(_card("wear_restriped_above", shooter.above(b, s, up=9.0, ahead=16.0), _describe(look) + "; new paint begins just ahead"))
    look = replace(_base(), condition=0.45, spread=0.12)
    shooter.paint(look, marks=True)
    cards.append(_card("wear_worn_with_patches_driver", shooter.driver(b, s), _describe(look) + "; with the road's patches and cracks"))
    shooter.close_game()
    return cards


def zone_cards():
    cards = []
    found = find(lambda spec: spec.road_class == "rural" and spec.lanes == 2 and not spec.one_way,
                 worlds=(("country", 18), ("crossroad", 11), ("crossroad", 14)), longer=900.0)
    if not found:
        return cards
    shooter, b, _ = found
    look = replace(_base(), zoned=True, condition=0.9)
    shooter.paint(look, marks=False, ground="grass")
    for s in np.linspace(80.0, b.edge.length - 90.0, 8):
        cards.append(_card(f"zones_{int(s)}m_above", shooter.above(b, float(s), up=12.0, ahead=26.0),
                           f"{b.edge.length:.0f} m road, {s:.0f} m along; double yellow on bends and near the ends"))
    shooter.close_game()
    return cards


def shoulder_cards():
    cards = []
    found = find(rural_two_lane)
    if not found:
        return cards
    shooter, b, s = found
    shooter.paint(None, ground="grass")
    for kind in ("gravel", "dirt", "paved", "mixed"):
        for ragged in (0.15, 0.55, 0.95):
            look = replace(_base(), shoulder=kind, ragged=ragged, condition=0.85)
            shooter.paint(look, marks=False)
            cards.append(_card(f"edge_{kind}_{int(ragged * 100)}_edge", shooter.edge(b, s), _describe(look)))
            if ragged == 0.55:
                cards.append(_card(f"edge_{kind}_{int(ragged * 100)}_close", shooter.close_edge(b, s), _describe(look)))
                cards.append(_card(f"edge_{kind}_{int(ragged * 100)}_driver", shooter.driver(b, s), _describe(look)))
    shooter.close_game()
    found = find(lambda spec: spec.road_class in ("rural", "street") and spec.shoulder < 0.12 and spec.sidewalk == 0.0)
    if found:
        shooter, b, s = found
        look = replace(_base(), shoulder="gravel", ragged=0.7, layout="centre", condition=0.7)
        shooter.paint(look, marks=False, ground="grass")
        cards.append(_card("edge_no_shoulder_edge", shooter.edge(b, s), _describe(look) + "; no shoulder: the pavement meets the grass"))
        cards.append(_card("edge_no_shoulder_driver", shooter.driver(b, s), _describe(look) + "; no shoulder"))
        shooter.close_game()
    return cards


def ground_cards():
    cards = []
    found = find(rural_two_lane)
    if not found:
        return cards
    shooter, b, s = found
    for ground in ("sand", "dirt", "snow", "grass"):
        for kind in ("gravel", "dirt"):
            look = replace(_base(), shoulder=kind, ragged=0.75, condition=0.6, spread=0.1)
            shooter.paint(look, marks=True, ground=ground)
            cards.append(_card(f"ground_{ground}_{kind}_edge", shooter.edge(b, s), f"{ground} ground; " + _describe(look)))
            if kind == "gravel":
                cards.append(_card(f"ground_{ground}_{kind}_driver", shooter.driver(b, s), f"{ground} ground; " + _describe(look)))
    shooter.close_game()
    return cards


def junction_cards():
    from src.sim.roads.junctions import approaches
    from src.sim.roads.paint import junction_condition
    from src.sim.roads.roadworks import network_seed

    cards = []
    shooter = Shooter("town", 2)
    shooter.paint(None)
    world = shooter.world
    seed = network_seed(world.network)
    shown = 0
    for junction in world.network.junctions.values():
        if junction.kind != "cross" or shown >= 6:
            continue
        for approach in approaches(world.network, junction):
            if not approach.control:
                continue
            b = world.built.edges[approach.edge]
            d = approach.direction
            lane = _driving_offset(world, b, d)
            s = approach.line_s
            eye = shooter.at(b, s - d * 9.0, lane, 1.4)
            cards.append(_card(f"junction{junction.id}_stop_line", shooter.shot(eye, shooter.at(b, s + d * 3.0, lane, 0.0)),
                               f"paint condition {junction_condition(junction.id, seed):.2f}"))
            shown += 1
            break
    shooter.close_game()
    return cards


def natural_cards():
    from src.sim.roads import paint

    cards = []
    for template, seed in NATURAL:
        shooter = Shooter(template, seed)
        looks = paint.looks(shooter.world.built, unpainted=shooter.env.road_type == "gravel")
        roads = sorted(shooter.world.built.edges.values(), key=lambda e: -e.edge.length)
        shown = 0
        for b in roads:
            if shown >= 3 or b.edge.length < 150.0:
                continue
            spots = [s for s in np.arange(50.0, b.edge.length - 50.0, 20.0) if _quiet(shooter.world, b, s, 30.0)]
            if not spots:
                continue
            s = float(spots[len(spots) // 2])
            label = (f"{shooter.env.road_type} road, {shooter.env.terrain_type}; {b.edge.spec.road_class}, "
                     f"{b.edge.spec.lanes} lanes; " + _describe(looks[b.edge.id]))
            cards.append(_card(f"{template}_{seed}_road{b.edge.id}_driver", shooter.driver(b, s), label))
            if b.edge.spec.sidewalk == 0.0 and template != "town":
                cards.append(_card(f"{template}_{seed}_road{b.edge.id}_edge", shooter.edge(b, s), label))
            shown += 1
        shooter.close_game()
    return cards


def weather_cards():
    cards = []
    found = find(rural_two_lane, worlds=SEARCH[:2], weather="wet", precipitation="rain", precipitation_strength=0.7)
    if found:
        shooter, b, s = found
        for cond, label in ((0.95, "new"), (0.45, "worn")):
            look = replace(_base(), condition=cond, spread=0.08, ragged=0.6)
            shooter.paint(look, marks=True, ground="grass")
            cards.append(_card(f"rain_{label}_driver", shooter.driver(b, s), "rain; " + _describe(look)))
        shooter.close_game()
    # In the dark the paint is lit by the car's own headlights: seen from where the drive starts.
    for name, hours in (("dusk", 19.4), ("night", 22.5)):
        shooter = Shooter("crossroad", 2, sun_time_hours=hours)
        car = shooter.env.car
        position = np.asarray(car.body.pos, dtype=float)
        forward = np.asarray(car.body.rot.rotate(np.array([0.0, 0.0, 1.0])), dtype=float)
        forward[1] = 0.0
        forward /= np.linalg.norm(forward)
        eye = position + np.array([0.0, 1.0, 0.0]) + forward * 1.0
        for cond, label in ((0.95, "new"), (0.45, "worn")):
            look = replace(_base(), condition=cond, spread=0.08, ragged=0.6)
            shooter.paint(look, marks=True)
            cards.append(_card(f"{name}_{label}_driver", shooter.shot(eye, eye + forward * 25.0 - np.array([0.0, 1.6, 0.0])),
                               f"{name}, in the headlights; " + _describe(look)))
        shooter.close_game()
    return cards


SECTIONS = (
    ("Which lines", lines_cards,
     "One stretch of a two-lane country road painted every way a road can be: double yellow, single solid, dashed "
     "(passing allowed), solid on one side and dashed on the other, centre line only, edge lines only, no lines. Then a "
     "four-lane road (all lines, lane lines without edge lines, edge lines only, one yellow line) and a road with a "
     "centre turn lane (solid outside, dashed towards the turn lane). Patches and cracks are left off here."),
    ("How worn", wear_cards,
     "The same stretch in each condition the game uses: new, good, faded, worn and nearly gone. The paint dulls and "
     "turns thin first, then breaks up; it varies along the road, between lines and from dash to dash. Then a worn "
     "road with a stretch re-striped, and a worn road with its patches and cracks."),
    ("Passing zones", zone_cards,
     "A two-lane country road with passing zones: the centre marking changes every few hundred metres, and is "
     "always a double yellow on bends and near either end."),
    ("Shoulders and edges", shoulder_cards,
     "Each shoulder (gravel, dirt, paved, and the old grey mix) from tidy to overgrown. The pavement crumbles into a "
     "gravel or dirt shoulder, the shoulder spills onto the grass, the grass grows back over it, and here and there "
     "a patch of bare earth. Last, a road with no shoulder, where the pavement meets the grass."),
    ("Other ground", ground_cards,
     "The same edges on sand, dirt, snow and grass, with gravel and dirt shoulders."),
    ("Stop lines and crosswalks", junction_cards,
     "Each junction's paint has its own age, from new to nearly gone."),
    ("As the game picks them", natural_cards,
     "Roads in ordinary worlds, each with the look the game chose for it (named under the picture). Gravel roads "
     "have no paint; town streets have kerbs, so no ragged edges."),
    ("Rain, dusk and night", weather_cards,
     "New and worn paint and ragged edges in the rain, at dusk and at night in the headlights."),
)


def render_sections(out_dir: Path, only=None) -> None:
    """Draw every section's pictures and write each section's cards to ``out_dir`` (run in its own process)."""
    os.environ["SDL_VIDEODRIVER"] = "offscreen"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ["VISUALIZE"] = "1"
    import pygame

    pygame.init()
    for k, (title, cards_of, _) in enumerate(SECTIONS):
        if only and title not in only:
            continue
        print(f"{title}...", flush=True)
        cards = cards_of()
        (out_dir / f"section{k}.html").write_text(f"<div class='grid road'>{''.join(cards)}</div>" if cards else "", encoding="utf-8")
        print(f"{title}: {len(cards)} pictures", flush=True)


def build_page(sections_dir: Path) -> str:
    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>Road paint and edges review</title><style>{CSS}{EXTRA_CSS}</style></head><body>",
        "<h1>Road paint and edges review</h1>",
        "<div class='top'><p>Type feedback under any picture, then copy it all. Every picture is from the game's own "
        "renderer, mid afternoon and dry unless it says otherwise, with no traffic.</p>",
        "<textarea id='general' placeholder='General notes' style='height:70px'></textarea>",
        "<p><button type='button' onclick='copyAll()'>Copy all feedback</button><span id='status'></span></p>",
        "<textarea id='out' readonly></textarea></div>",
    ]
    for k, (title, _, note) in enumerate(SECTIONS):
        path = sections_dir / f"section{k}.html"
        body = path.read_text(encoding="utf-8") if path.exists() else ""
        parts.append(f"<h2>{html.escape(title)}</h2><p class='note'>{html.escape(note)}</p>")
        parts.append(body or "<p class='note'>No pictures: no road of the kind was found, or the renderer stopped.</p>")
    parts.append(f"<script>{JS}</script></body></html>")
    return "".join(parts)


def main(argv=None) -> None:
    import subprocess
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="debug/paint_review.html")
    parser.add_argument("--only", action="append", help="draw only this section (by title); may be repeated")
    parser.add_argument("--render", metavar="DIR", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.render:
        render_sections(Path(args.render), args.only)
        return
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        command = [sys.executable, "-m", "tools.paint_review", "--render", scratch]
        for title in args.only or ():
            command += ["--only", title]
        done = subprocess.run(command)
        if done.returncode != 0:
            print("Some pictures are missing: the renderer stopped early.")
        out.write_text(build_page(Path(scratch)), encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

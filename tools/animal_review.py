"""Write a self-contained HTML page for reviewing the animals, the birds and the power lines.

Run from the repository root::

    .venv/bin/python -m tools.animal_review [--out debug/animal_review.html] [--count 6]

For every species: each of its loops (idle, graze or peck, walk, run, alert, hide, and
for birds fly and glide) playing in real time, from the side and from three quarters,
as the game bakes them; then a row of seeds, for how much they differ in size, coat and
markings.  Then a span of power line with birds on it, and a table of how each species
behaves.  Every card has a feedback box; "Copy all feedback" collects them.
"""

from __future__ import annotations

import argparse
import html
import math
from pathlib import Path
from typing import List, Sequence

import numpy as np
from PIL import Image

from src.sim.actors.animals import (
    ANIMALS, BIRDS, CYCLE_ROWS, FUR, GAITS, KINDS, MARKING, build_animal, loop_rate, pose_animal, random_animal_spec,
    random_temperament, stride_length,
)
from src.sim.actors.mesh import placed
from src.sim.actors.preview import bounds_of, ground, render
from tools.actor_review import _card, _gif, _png, _side_by_side
from tools.asset_review import CSS, JS

EXTRA_CSS = """
.grid.long{grid-template-columns:repeat(auto-fill,minmax(520px,1fr))}
.grid.loops{grid-template-columns:repeat(auto-fill,minmax(330px,1fr))}
.grid.seeds{grid-template-columns:repeat(auto-fill,minmax(250px,1fr))}
.pic{background:#9db3c6;padding:0;overflow:hidden}
.pic img{image-rendering:auto}
table{border-collapse:collapse;font-size:12px;background:#fff} td,th{border:1px solid #d5d8dc;padding:3px 7px;text-align:right}
th{background:#eef0f2} td:first-child,th:first-child{text-align:left}
.note{color:#555;max-width:900px}
"""
GROUND = (0.42, 0.52, 0.34)
ROAD = (0.33, 0.33, 0.34)
MIN_LOOP_S = 0.4          # loops faster than this (a songbird's wings) are shown slowed down

LABEL = {"idle": "idle", "graze": "graze", "walk": "walk", "run": "run", "alert": "alert", "hide": "hide",
         "fly": "fly (flapping)", "glide": "glide"}
BIRD_LABEL = dict(LABEL, graze="peck", walk="walk / hop", run="run (wings half open)")


def painted(model, spec, coat=None, marking=None) -> np.ndarray:
    """The model's triangles in its own coat and markings (the game paints each animal its own)."""
    out = model.triangles.copy()
    out[model.parts == int(FUR), 6:9] = np.asarray(coat if coat is not None else spec.coat) * out[model.parts == int(FUR), 6:9]
    out[model.parts == int(MARKING), 6:9] = (np.asarray(marking if marking is not None else spec.marking)
                                             * out[model.parts == int(MARKING), 6:9])
    return out


def posed(model, triangles: np.ndarray, gait: str, phase: float) -> np.ndarray:
    m = np.asarray(pose_animal(model, gait, phase))[model.bones]
    out = triangles.copy()
    out[:, :3] = np.einsum("nij,nj->ni", m[:, :3, :3], triangles[:, :3]) + m[:, :3, 3]
    out[:, 3:6] = np.einsum("nij,nj->ni", m[:, :3, :3], triangles[:, 3:6])
    return out


def _gaits(species: str) -> Sequence[str]:
    return GAITS if species in BIRDS else tuple(g for g in GAITS if g not in ("fly", "glide"))


def _frame(model, triangles: np.ndarray, gaits: Sequence[str], yaw: float, pitch: float):
    """One framing for every pose of every loop, so the animal keeps its size from loop to loop."""
    lo = np.full(4, np.inf)
    hi = np.full(4, -np.inf)
    for gait in gaits:
        for k in range(0, CYCLE_ROWS, 4):
            b = np.array(bounds_of(posed(model, triangles, gait, k / CYCLE_ROWS), yaw, pitch))
            lo, hi = np.minimum(lo, b), np.maximum(hi, b)
    x0, x1, y0, y1 = lo[0], hi[1], min(lo[2], -0.02), hi[3]
    pad = 0.08 * max(x1 - x0, y1 - y0)
    return (x0 - pad, x1 + pad, y0 - pad, y1 + pad)


def loop_cards(species: str, seed: int = 0, frames: int = 16) -> List[str]:
    spec = random_animal_spec(seed, species)
    model = build_animal(spec)
    temper = random_temperament(seed, species)
    tri = painted(model, spec)
    gaits = _gaits(species)
    views = ((90.0, 6.0), (35.0, 14.0))
    frames_of = {v: _frame(model, tri, gaits, *v) for v in views}
    size = max(spec.length, spec.height, 0.05)
    floor = ground(-0.9 * size, 0.9 * size, -0.9 * size, 0.9 * size, ROAD if species in BIRDS else GROUND)
    labels = BIRD_LABEL if species in BIRDS else LABEL
    cards = []
    for gait in gaits:
        speed = temper.walk if gait == "walk" else temper.run if gait == "run" else 0.0
        rate = loop_rate(spec, gait, speed)
        seconds = 1.0 / max(rate, 1e-3)
        shown = max(seconds, MIN_LOOP_S)
        pictures = []
        for k in range(frames):
            tris = np.concatenate([posed(model, tri, gait, k / frames), floor]) if gait not in ("fly", "glide") \
                else posed(model, tri, gait, k / frames)
            pictures.append(_side_by_side([render(tris, (165, 125), yaw=yaw, pitch=pitch, bounds=frames_of[(yaw, pitch)])
                                           for yaw, pitch in views]))
        meta = [labels[gait], f"loop {seconds:.2f} s"]
        if speed:
            meta.append(f"{speed:.1f} m/s, {stride_length(spec, gait):.2f} m a loop")
        if shown > seconds * 1.01:
            meta.append(f"shown {shown / seconds:.0f}x slower")
        cards.append(_card(f"{species}#{gait}#seed={seed}", " | ".join(meta), [_gif(pictures, shown)]))
    return cards


def seed_cards(species: str, count: int) -> List[str]:
    """``count`` of a species side by side: how much they differ."""
    cards = []
    specs = [random_animal_spec(seed, species) for seed in range(count)]
    tallest = max(max(s.length, s.height) for s in specs)
    for spec in specs:
        model = build_animal(spec)
        tri = posed(model, painted(model, spec), "idle", 0.2)
        frame = (-0.62 * tallest, 0.62 * tallest, -0.05 * tallest, 0.85 * tallest)
        views = [render(tri, (125, 110), yaw=yaw, pitch=10.0, bounds=frame) for yaw in (70.0, 150.0)]
        extras = [f for f in spec.features if f not in ("small_ears",)]
        meta = (f"size {spec.size:.2f} | {spec.length:.2f} m long, {spec.height:.2f} m tall | {spec.mass_kg:.1f} kg | "
                f"{spec.pattern}" + (" | " + ", ".join(extras) if extras else ""))
        cards.append(_card(f"{species}#seed={spec.seed}", meta, [_png(_side_by_side(views))]))
    return cards


def powerline_card() -> str:
    """A pole and its wires, with birds sitting on them."""
    from src.sim.roads.powerlines import WIRE, WOOD, INSULATOR, _sag, _wire
    from src.sim.actors.mesh import MeshBuilder, Part

    mb = MeshBuilder()
    height = 10.0
    top = np.array([0.0, height, 0.0])
    mb.use(Part.TRIM, WOOD)
    mb.frustum((0.0, 0.0, 0.0), top, 0.15, 0.11, 7)
    arm = top + np.array([0.0, -0.35, 0.0])
    mb.frustum(arm - np.array([1.15, 0.0, 0.0]), arm + np.array([1.15, 0.0, 0.0]), 0.055, 0.055, 4)
    mb.use(Part.TRIM, INSULATOR)
    ends = []
    for k in (-1.0, 0.0, 1.0):
        foot = arm + np.array([0.95 * k, 0.05, 0.0]) if k else top + np.array([0.0, 0.02, 0.0])
        mb.frustum(foot, foot + np.array([0.0, 0.16, 0.0]), 0.04, 0.03, 5)
        ends.append(foot + np.array([0.0, 0.17, 0.0]))
    ends.append(top + np.array([0.17, -2.6, 0.0]))
    mb.use(Part.TRIM, WIRE)
    span = 40.0
    birds = []
    for w, a in enumerate(ends):
        for direction in (-1.0, 1.0):
            b = a + np.array([0.0, 0.0, direction * span])
            sag = (0.008 + 0.0006 * span) * span * (1.4 if w == 3 else 1.0)
            t = np.linspace(0.0, 1.0, 12)
            _wire(mb, _sag(a, b, sag, t), 0.03 if w < 3 else 0.045)
    # Birds: a row of small ones on a wire, a crow on the pole top, a hawk on the crossarm.
    sitting = [("songbird", 3, (ends[0], 0.10)), ("songbird", 4, (ends[0], 0.13)), ("robin", 2, (ends[2], 0.09)),
               ("dove", 5, (ends[3], 0.12)), ("dove", 6, (ends[3], 0.15))]
    tris = [mb.arrays()[0]]
    for species, seed, (a, u) in sitting:
        b = a + np.array([0.0, 0.0, span])
        sag = (0.008 + 0.0006 * span) * span * (1.4 if a is ends[3] else 1.0)
        p = _sag(a, b, sag, np.array([u]))[0]
        spec = random_animal_spec(seed, species)
        model = build_animal(spec)
        tris.append(placed(posed(model, painted(model, spec), "idle", 0.1), p + np.array([0.0, 0.015, 0.0]), math.pi / 2))
    for species, seed, at, yaw in (("crow", 1, top + np.array([0.0, 0.22, 0.0]), math.pi / 2),
                                   ("hawk", 2, arm + np.array([-1.05, 0.05, 0.0]), math.pi / 2)):
        spec = random_animal_spec(seed, species)
        model = build_animal(spec)
        tris.append(placed(posed(model, painted(model, spec), "idle", 0.3), at, yaw))
    on_wire = np.concatenate(tris[1:1 + len(sitting)])
    tris = np.concatenate(tris)
    x0, x1, y0, y1 = bounds_of(on_wire, 75.0, 6.0)
    pad = 0.25 * (x1 - x0)
    close = render(tris, (520, 300), yaw=75.0, pitch=6.0, bounds=(x0 - pad, x1 + pad, y0 - 0.6 * pad, y1 + 0.6 * pad),
                   supersample=3)
    near = render(tris, (520, 360), yaw=75.0, pitch=8.0, bounds=(-6.0, 5.0, 4.5, 11.2), supersample=3)
    whole = render(tris, (520, 360), yaw=60.0, pitch=4.0, bounds=(-22.0, 22.0, -1.0, 12.0), supersample=3)
    return _card("power_line", "pole 10 m, three wires and a lower cable, 40 m spans; birds sitting on them",
                 [_png(close), _png(near), _png(whole)])


def behaviour_table() -> str:
    head = ("<table><tr><th>species</th><th>walk / run (m/s)</th><th>notices a car at (m)</th><th>runs at (m)</th>"
            "<th>reacts in (s)</th><th>freezes</th><th>bolts any way</th><th>does not mind cars</th><th>roams over roads</th>"
            "<th>zigzags (/s)</th><th>flies (m/s)</th><th>takes off in (s)</th><th>will not fly</th><th>perches</th>"
            "<th>in the road</th></tr>")
    rows = [head]
    for species in ANIMALS + BIRDS:
        k = KINDS[species]
        bird = species in BIRDS
        rows.append(
            f"<tr><td>{species.replace('_', ' ')}</td><td>{k.walk:.1f} / {k.run:.1f}</td><td>{k.notice:.0f}</td>"
            f"<td>{k.flee:.0f}</td><td>{k.reaction[0]:.1f}-{k.reaction[1]:.1f}</td><td>{100 * k.freeze:.0f}%</td>"
            f"<td>{100 * k.toward:.0f}%</td><td>{100 * k.calm:.0f}%</td><td>{100 * k.roams:.0f}%</td><td>{k.zigzag:.1f}</td>"
            f"<td>{k.fly if bird else 0:.0f}</td><td>{(f'{k.takeoff[0]:.2f}-{k.takeoff[1]:.2f}' if bird else '')}</td>"
            f"<td>{(f'{100 * k.stubborn:.0f}%' if bird else '')}</td><td>{(f'{100 * k.perches:.0f}%' if bird else '')}</td>"
            f"<td>{(f'{100 * k.road:.0f}%' if bird else '')}</td></tr>")
    rows.append("</table>")
    note = ("<p class='note'>Each animal draws its own numbers around its kind's: distances 0.6 to 1.5 times, "
            "speeds 0.8 to 1.2 times. Distances stretch with the car's speed. Every animal goes through the same "
            "phases (idle, wander, alert, frozen, flee, hide, and walking off the road when a car has stood over it "
            "a few seconds); birds also take off, fly, land, perch and soar. Hitting any animal ends the drive.</p>")
    return note + "".join(rows)


def build_page(count: int = 6) -> str:
    count = max(1, int(count))
    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        "<title>Animal review</title>",
        "<meta name='claude:search' content='A review sheet of low-poly animals and birds for a driving simulator: every "
        "species playing each of its animation loops (idle, graze, walk, run, alert, hide, fly, glide), rows of random "
        "variants, power lines with birds on the wires, and a behaviour table. Each picture has a feedback box, and the "
        "notes can be copied together.'>",
        f"<style>{CSS}{EXTRA_CSS}</style></head><body>",
        "<h1>Animals, birds and power lines</h1>",
        "<div class='top'><p>Every loop plays in real time, as the game bakes it (16 poses a loop), from the side and "
        "from three quarters. Type feedback under anything, then copy it all. Each id names the species, the loop "
        "and the seed.</p>",
        "<textarea id='general' placeholder='General notes' style='height:70px'></textarea>",
        "<p><button type='button' onclick='copyAll()'>Copy all feedback</button><span id='status'></span></p>",
        "<textarea id='out' readonly></textarea></div>",
    ]
    contents = " · ".join(f"<a href='#{s}'>{s.replace('_', ' ')}</a>" for s in ANIMALS + BIRDS)
    parts.append(f"<p>{contents} · <a href='#power'>power lines</a> · <a href='#behaviour'>behaviour</a></p>")
    for title, group in (("Animals", ANIMALS), ("Birds", BIRDS)):
        parts.append(f"<h2>{title}</h2>")
        for species in group:
            parts.append(f"<h3 id='{species}'>{html.escape(species.replace('_', ' '))}: every loop</h3>")
            parts.append(f"<div class='grid loops'>{''.join(loop_cards(species))}</div>")
            parts.append(f"<h3>{html.escape(species.replace('_', ' '))}: {count} seeds</h3>")
            parts.append(f"<div class='grid seeds'>{''.join(seed_cards(species, count))}</div>")
    parts.append("<h2 id='power'>Power lines</h2>")
    parts.append(f"<div class='grid long'>{powerline_card()}</div>")
    parts.append("<h2 id='behaviour'>Behaviour</h2>" + behaviour_table())
    parts.append(f"<script>{JS}</script></body></html>")
    return "".join(parts)


def write_page(path="debug/animal_review.html", count: int = 6) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_page(count=count), encoding="utf-8")
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="debug/animal_review.html")
    parser.add_argument("--count", type=int, default=6, help="seeds of each species")
    args = parser.parse_args(argv)
    out = write_page(args.out, count=args.count)
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

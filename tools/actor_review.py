"""Write a self-contained HTML page for reviewing traffic vehicles and people.

Run from the repository root::

    .venv/bin/python -m tools.actor_review [--out debug/actor_review.html] [--count 6]

Every asset is a card with its picture (moving, for walks, runs and pedalling),
an id that names its seed, its key numbers and a feedback box.  "Copy all
feedback" collects the filled-in boxes as ``id: feedback`` lines.  The last
section tabulates the behaviour of a sample of drivers.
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

from src.sim.actors import (
    CAR_KINDS, assembled, build_person, build_rider, build_vehicle, cycle_rate, placed, pose_person, pose_rider,
    random_cyclist, random_driver, random_group, random_motorcyclist, random_person_spec, random_vehicle_spec,
    random_walker,
)
from src.sim.actors.preview import bounds_of, ground, render
from tools.asset_review import CSS, JS

EXTRA_CSS = """
.grid.long{grid-template-columns:repeat(auto-fill,minmax(520px,1fr))}
.pic{background:#8fa6bd;padding:0;overflow:hidden}
table{border-collapse:collapse;font-size:12px;background:#fff} td,th{border:1px solid #d5d8dc;padding:3px 7px;text-align:right}
th{background:#eef0f2} td:first-child,th:first-child,td:nth-child(2){text-align:left}
"""
FRAMES = 16


def _png(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _gif(frames: Sequence[Image.Image], seconds: float) -> str:
    """A looping picture that plays ``frames`` in ``seconds``."""
    palette = frames[0].quantize(colors=96, method=Image.MEDIANCUT)
    quantised = [frame.quantize(palette=palette, dither=Image.NONE) for frame in frames]
    buf = io.BytesIO()
    quantised[0].save(buf, format="GIF", save_all=True, append_images=quantised[1:], loop=0,
                      duration=max(20, int(round(1000.0 * seconds / len(frames)))))
    return "data:image/gif;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _card(asset_id: str, meta: str, pictures: Sequence[str]) -> str:
    safe = html.escape(asset_id, quote=True)
    images = "".join(f'<img alt="{safe}" src="{uri}">' for uri in pictures)
    return (
        f'<div class="card"><div class="pic">{images}</div><div class="id">{safe}</div>'
        f'<div class="meta">{html.escape(meta)}</div>'
        f'<textarea data-id="{safe}" placeholder="feedback"></textarea></div>'
    )


def _side_by_side(images: Sequence[Image.Image]) -> Image.Image:
    sheet = Image.new("RGB", (sum(i.width for i in images), max(i.height for i in images)))
    x = 0
    for image in images:
        sheet.paste(image, (x, 0))
        x += image.width
    return sheet


def _vehicle_meta(spec) -> str:
    parts = [f"{spec.paint_name}", f"{spec.length:.1f} x {spec.width:.2f} x {spec.height:.2f} m", f"{spec.mass_kg:.0f} kg"]
    if spec.dirt > 0.3:
        parts.append(f"dirt {spec.dirt:.1f}")
    parts += list(spec.accessories)
    parts += [f"{name.replace('_', ' ')} out" for name in spec.lights_out]
    return " | ".join(parts)


def car_cards(kind: str, count: int) -> List[str]:
    cards = []
    for seed in range(count):
        spec = random_vehicle_spec(seed, kind)
        tris = assembled(build_vehicle(spec), spin=0.4, steer=0.25)
        views = [render(tris, (250, 170), yaw=38.0, pitch=14.0), render(tris, (250, 170), yaw=148.0, pitch=14.0)]
        style = spec.opts["style"]
        cards.append(_card(f"{kind}#seed={seed}", _vehicle_meta(spec) + f" | {style.tail} tail lights", [_png(_side_by_side(views))]))
    return cards


def truck_cards(kind: str, count: int) -> List[str]:
    cards = []
    for seed in range(count):
        spec = random_vehicle_spec(seed, kind)
        model = build_vehicle(spec)
        tris = assembled(model, spin=0.4, articulation=0.12 if model.trailer is not None else 0.0)
        size = (520, 210) if kind == "semi" else (300, 210)
        views = [render(tris, size, yaw=42.0, pitch=13.0), render(tris, size, yaw=140.0, pitch=13.0)]
        meta = _vehicle_meta(spec)
        o = spec.opts
        if kind == "semi":
            meta += f" | {o['cab']}{', sleeper' if o['sleeper'] else ', day cab'} | {o['axles']} axles"
            if spec.trailer is not None:
                t = spec.trailer
                load = f" ({t.opts['load']})" if t.opts.get("load") else ""
                meta += (f" | trailer: {t.opts['type'].replace('_', ' ')}{load}, {t.length:.1f} m, {t.mass_kg:.0f} kg"
                         f" | {spec.overall_length:.1f} m overall")
            else:
                meta += " | no trailer"
        elif kind == "box_truck":
            meta += f" | {o['cab']} | box {o['box_len']:.1f} m | {o['axles']} axles | {o['decal']}"
        cards.append(_card(f"{kind}#seed={seed}", meta, [_png(views[0]), _png(views[1])] if kind == "semi"
                           else [_png(_side_by_side(views))]))
    return cards


def motorcycle_cards(count: int) -> List[str]:
    cards = []
    for seed in range(count):
        bike, rider, passenger = random_motorcyclist(seed)
        model = build_rider(build_vehicle(bike), rider, passenger)
        tris = model.posed(pose_rider(model, 0.5))
        frame = (-1.35, 1.35, 0.0, 1.95)
        views = [render(tris, (250, 200), yaw=90.0, pitch=6.0, bounds=frame),
                 render(tris, (250, 200), yaw=150.0, pitch=12.0, bounds=frame)]
        meta = f"{bike.opts['style']} | {_vehicle_meta(bike)} | rider {rider.height:.2f} m" + (" | passenger" if passenger else "")
        cards.append(_card(f"motorcycle#seed={seed}", meta, [_png(_side_by_side(views))]))
    return cards


def cyclist_cards(count: int) -> List[str]:
    cards = []
    for seed in range(count):
        bike, person = random_cyclist(seed)
        model = build_rider(build_vehicle(bike), person)
        frame = (-1.2, 1.2, 0.0, 2.0)
        frames = []
        for k in range(FRAMES):
            tris = model.posed(pose_rider(model, 2.0 * math.pi * k / FRAMES))
            frames.append(_side_by_side([render(tris, (230, 200), yaw=90.0, pitch=6.0, bounds=frame),
                                         render(tris, (230, 200), yaw=35.0, pitch=10.0, bounds=frame)]))
        meta = (f"{bike.opts['style']} bike, {bike.paint_name} | {person.age} {person.height:.2f} m | "
                f"{person.headwear if person.headwear != 'none' else 'bare head'}" + "".join(f" | {e}" for e in bike.accessories))
        cards.append(_card(f"cyclist#seed={seed}", meta, [_gif(frames, 0.85)]))
    return cards


def _person_meta(spec) -> str:
    parts = [spec.age, f"{spec.height:.2f} m", f"build {spec.build:.2f}", spec.top_style, spec.bottom_style]
    if spec.headwear != "none":
        parts.append(spec.headwear)
    parts += list(spec.accessories)
    return " | ".join(parts)


def person_cards(count: int) -> List[str]:
    cards = []
    frame = (-0.62, 0.62, 0.0, 2.08)
    for seed in range(count):
        spec = random_person_spec(seed)
        model = build_person(spec)
        tris = model.posed(pose_person(model, "stand"))
        views = [render(tris, (115, 200), yaw=yaw, pitch=7.0, bounds=frame) for yaw in (20.0, 95.0, 160.0)]
        cards.append(_card(f"person#seed={seed}", _person_meta(spec), [_png(_side_by_side(views))]))
    return cards


def gait_cards(gait: str, count: int) -> List[str]:
    """People walking or running on the spot, each at their own pace, in real time."""
    cards = []
    frame = (-0.95, 0.95, 0.0, 2.1)
    for seed in range(count):
        spec = random_person_spec(1000 + seed)
        model = build_person(spec)
        speed = spec.walk_speed * (1.0 if gait == "walk" else 2.9)
        frames = []
        for k in range(FRAMES):
            tris = np.concatenate([model.posed(pose_person(model, gait, k / FRAMES, speed)), ground(-0.5, 0.5, -0.9, 0.9)])
            frames.append(_side_by_side([render(tris, (165, 210), yaw=90.0, pitch=4.0, bounds=frame),
                                         render(tris, (165, 210), yaw=30.0, pitch=8.0, bounds=frame)]))
        rate = cycle_rate(model, gait, speed)
        meta = (f"{_person_meta(spec)} | {speed:.1f} m/s, {2.0 * rate * 60.0:.0f} steps/min | swing {spec.arm_swing:.1f}, "
                f"bounce {spec.bounce:.1f}" + (f", limp {spec.limp:.1f}" if spec.limp else "")
                + (f", sway {spec.sway:.1f}" if spec.sway > 0.2 else "") + (f", stoop {spec.stoop:.2f}" if spec.stoop > 0.08 else ""))
        cards.append(_card(f"{gait}#seed={1000 + seed}", meta, [_gif(frames, 1.0 / rate)]))
    return cards


def group_cards(count: int) -> List[str]:
    cards = []
    for seed in range(count):
        members = random_group(seed)
        tris = [ground(-1.6, 1.6, -4.5, 1.2)]
        for i, (spec, (across, along)) in enumerate(members):
            model = build_person(spec)
            tris.append(placed(model.posed(pose_person(model, "walk", (0.37 * i) % 1.0)), (across, 0.0, along)))
        ages = ", ".join(spec.age for spec, _ in members)
        cards.append(_card(f"group#seed={seed}", f"{len(members)} people: {ages}",
                           [_png(render(np.concatenate(tris), (330, 230), yaw=28.0, pitch=16.0))]))
    return cards


def traits_table(count: int) -> str:
    rows = ["<table><tr><th>seed</th><th>profile</th><th>speed vs limit (mph)</th><th>headway (s)</th><th>reaction (s)</th>"
            "<th>accel / brake (m/s2)</th><th>stop signs</th><th>runs reds</th><th>lane wander (m)</th><th>glances / min</th>"
            "<th>lane changes / km</th><th>brakes for nothing / h</th></tr>"]
    for seed in range(count):
        d = random_driver(seed)
        rows.append(
            f"<tr><td>{seed}</td><td>{d.profile}</td><td>{d.speed_offset_mph:+.1f}</td><td>{d.headway_s:.2f}</td>"
            f"<td>{d.reaction_s:.2f}</td><td>{d.accel_mps2:.1f} / {d.decel_mps2:.1f}</td><td>{d.stop_sign}</td>"
            f"<td>{100.0 * d.red_run_per_light:.1f}%</td><td>{d.wander_m:.2f}</td><td>{d.glance_per_min:.1f}</td>"
            f"<td>{d.lane_change_per_km:.2f}</td><td>{d.phantom_brake_per_hour:.1f}</td></tr>")
    rows.append("</table>")
    sample = [random_driver(seed) for seed in range(4000)]
    offsets = np.array([d.speed_offset_mph for d in sample])
    profiles = {p: sum(d.profile == p for d in sample) / len(sample) for p in ("ordinary", "timid", "aggressive", "distracted", "drunk")}
    stops = {s: sum(d.stop_sign == s for d in sample) / len(sample) for s in ("full", "rolling", "run")}
    walkers = [random_walker(seed, random_person_spec(seed)) for seed in range(2000)]
    summary = (
        f"<p>Of 4000 drivers in the normal mix: {100.0 * np.mean(np.abs(offsets) <= 10.0):.0f}% cruise within 10 mph of the limit "
        f"(middle {np.median(offsets):+.1f} mph); "
        + ", ".join(f"{100.0 * share:.0f}% {name}" for name, share in profiles.items()) + "; at stop signs "
        + ", ".join(f"{100.0 * share:.1f}% {name}" for name, share in stops.items())
        + f". Of 2000 walkers: {100.0 * np.mean([w.profile == 'distracted' for w in walkers]):.0f}% distracted, "
        f"{100.0 * np.mean([w.profile == 'drunk' for w in walkers]):.0f}% drunk.</p>"
    )
    return summary + "".join(rows)


def build_page(count: int = 6) -> str:
    """Return the review page as an HTML string, with ``count`` seeds of each kind."""
    count = max(1, int(count))
    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>Traffic asset review</title><style>{CSS}{EXTRA_CSS}</style></head><body>",
        "<h1>Traffic asset review</h1>",
        "<div class='top'><p>Type feedback under any asset, then copy it all. Each id names the seed that made it.</p>",
        "<textarea id='general' placeholder='General notes' style='height:70px'></textarea>",
        "<p><button type='button' onclick='copyAll()'>Copy all feedback</button><span id='status'></span></p>",
        "<textarea id='out' readonly></textarea></div>",
        "<h2>Cars</h2>",
    ]

    def section(title: str, cards: List[str], grid: str = "wide", level: str = "h3") -> None:
        parts.append(f"<{level}>{html.escape(title)}</{level}><div class='grid {grid}'>{''.join(cards)}</div>")

    for kind in CAR_KINDS:
        section(kind, car_cards(kind, count), "long")
    parts.append("<h2>Trucks</h2>")
    section("step_van", truck_cards("step_van", count), "long")
    section("box_truck", truck_cards("box_truck", count), "long")
    section("semi", truck_cards("semi", count), "long")
    parts.append("<h2>Two wheels</h2>")
    section("motorcycles", motorcycle_cards(count), "long")
    section("cyclists (pedalling)", cyclist_cards(count), "long")
    parts.append("<h2>People</h2>")
    section("standing", person_cards(3 * count))
    section("walking", gait_cards("walk", count))
    section("running", gait_cards("run", count))
    section("groups", group_cards(count))
    parts.append("<h2>Driver behaviour</h2>" + traits_table(24))
    parts.append(f"<script>{JS}</script></body></html>")
    return "".join(parts)


def write_page(path="debug/actor_review.html", count: int = 6) -> Path:
    """Write the review page to *path* and return the path."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_page(count=count), encoding="utf-8")
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="debug/actor_review.html")
    parser.add_argument("--count", type=int, default=6, help="seeds of each kind")
    args = parser.parse_args(argv)
    out = write_page(args.out, count=args.count)
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

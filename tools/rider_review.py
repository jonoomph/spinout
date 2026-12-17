"""Write a self-contained HTML page for reviewing scooters, skateboards, one-wheels and their
riders, and how everyone on the sidewalk (and the animals) stops, turns round and sets off.

Run from the repository root::

    .venv/bin/python -m tools.rider_review [--out debug/rider_review.html] [--count 3]

The page has, in order:

* every board, adult's and child's, a few seeds of each;
* every rider's loops as the game bakes and draws them: a push (kick scooters and
  skateboards), a ride, stopped with a foot down, and a stop and set off again;
* the scooters and skateboards left about as junk (on their side, on a stand, wheels up);
* clips recorded from the traffic itself, in real time: someone of each kind (on foot, on a
  bicycle, on each board) slowing to the end of a walk, turning round and setting off again,
  or stopping at a corner and crossing; and animals turning round where they stand.

Every card has a feedback box; "Copy all feedback" collects them.
"""

from __future__ import annotations

import argparse
import html
import math
from itertools import cycle
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from src.sim.actors.boards import BOARD_KINDS, POWERED, build_board, random_board_spec
from src.sim.actors.preview import bounds_of, ground, render
from src.sim.traffic.render import FIRST, SECOND, ActorMesh, animal_mesh, mesh_of, pose_rows
from tools.actor_review import _card, _gif, _png, _side_by_side
from tools.asset_review import CSS, JS

EXTRA_CSS = """
.grid.wide{grid-template-columns:repeat(auto-fill,minmax(560px,1fr))}
.grid.loops{grid-template-columns:repeat(auto-fill,minmax(330px,1fr))}
.grid.boards{grid-template-columns:repeat(auto-fill,minmax(250px,1fr))}
.pic{background:#9db3c6;padding:0;overflow:hidden}
.note{color:#555;max-width:900px}
"""
GRASS = (0.40, 0.50, 0.33)
PAVING = (0.62, 0.62, 0.60)
TRAIL = (0.30, 0.30, 0.32)
LABEL = {"kick_scooter": "kick scooter", "e_scooter": "electric scooter", "skateboard": "skateboard",
         "onewheel": "one-wheel"}
FPS = 15


# -- posing what the game draws ---------------------------------------------------------------


def posed(mesh: ActorMesh, row: Sequence[float], first=(0.6, 0.6, 0.6), second=(0.3, 0.3, 0.35)) -> np.ndarray:
    """``mesh`` posed as the game poses it for one instance (``row``: two pose rows and a blend),
    painted ``first`` and ``second`` where it takes the instance's colours: ``(n, 10)`` triangles."""
    r0, r1, b = int(row[0]), int(row[1]), float(row[2])
    m = (1.0 - b) * mesh.poses[r0].astype(float) + b * mesh.poses[r1].astype(float)      # (bones, 3, 4)
    v = mesh.vertices.astype(float)
    bone = v[:, 11].astype(int)
    rot, move = m[bone, :, :3], m[bone, :, 3]
    out = np.zeros((len(v), 10), dtype="f4")
    out[:, :3] = np.einsum("nij,nj->ni", rot, v[:, :3]) + move
    normal = np.einsum("nij,nj->ni", rot, v[:, 3:6])
    out[:, 3:6] = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    out[:, 6:10] = v[:, 6:10]
    for tag, colour in ((FIRST, first), (SECOND, second)):
        chosen = v[:, 10] == tag
        out[chosen, 6:9] = v[chosen, 6:9] * np.asarray(colour)
    return out


def placed(triangles: np.ndarray, x: float, y: float, z: float, yaw: float) -> np.ndarray:
    """``triangles`` turned to ``yaw`` (forward is +z, turning towards +x) and put at ``x, y, z``."""
    c, s = math.cos(yaw), math.sin(yaw)
    turn = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    out = triangles.copy()
    out[:, :3] = triangles[:, :3] @ turn.T + [x, y, z]
    out[:, 3:6] = triangles[:, 3:6] @ turn.T
    return out


def _grid(x: float, z: float, reach: float, every: float = 1.5) -> np.ndarray:
    """Joints in the paving, every ``every`` metres round ``x, z``: so going along shows."""
    lines = []
    for c in np.arange(math.floor((x - reach) / every) * every, x + reach, every):
        lines.append(ground(c - 0.02, c + 0.02, z - reach, z + reach, (0.50, 0.50, 0.49)))
    for c in np.arange(math.floor((z - reach) / every) * every, z + reach, every):
        lines.append(ground(x - reach, x + reach, c - 0.02, c + 0.02, (0.50, 0.50, 0.49)))
    out = np.concatenate(lines)
    out[:, 1] += 0.006
    return out


def _trail(points: np.ndarray, width: float = 0.05) -> np.ndarray:
    """A thin dark line on the ground along ``points`` (x, z): where it went."""
    rows = []
    for (x0, z0), (x1, z1) in zip(points[:-1], points[1:]):
        dx, dz = x1 - x0, z1 - z0
        n = math.hypot(dx, dz)
        if n < 1e-4:
            continue
        px, pz = -dz / n * width, dx / n * width
        corners = [(x0 + px, 0.012, z0 + pz), (x1 + px, 0.012, z1 + pz), (x1 - px, 0.012, z1 - pz), (x0 - px, 0.012, z0 - pz)]
        rows += [(*corners[i], 0.0, 1.0, 0.0, *TRAIL, 1.0) for i in (0, 1, 2, 0, 2, 3)]
    return np.asarray(rows, dtype="f4").reshape(-1, 10)


# -- the boards -------------------------------------------------------------------------------


def board_cards(count: int) -> List[str]:
    cards = []
    for kind in BOARD_KINDS:
        for child in ((False, True) if kind != "onewheel" else (False,)):
            for seed in range(count):
                spec = random_board_spec(seed * 31 + 7, kind, child)
                tris = np.concatenate([build_board(spec).triangles, ground(-0.5, 0.5, -0.7, 0.7, PAVING)])
                pics = [render(tris, (240, 200), yaw, pitch) for yaw, pitch in ((90.0, 6.0), (35.0, 28.0))]
                meta = (f"{'child' if spec.child else 'adult'} · deck {spec.deck_length:.2f} m · wheels "
                        f"{2 * spec.wheel_radius * 100:.0f} cm · {spec.cruise:.1f} m/s"
                        + (f" · bar {spec.stem:.2f} m" if spec.stem else "") + (" · rental" if spec.rental else ""))
                cards.append(_card(f"board/{kind}/{'child' if spec.child else 'adult'}/{seed}", meta,
                                   [_png(_side_by_side(pics))]))
    return cards


# -- the riders' loops ------------------------------------------------------------------------


def _rider_model(kind: str, child: bool, seed: int):
    from src.sim.actors.boards import random_board_rider
    from src.sim.traffic.sim import Model

    # A rider of the kind and age asked for: the first seed that draws one.
    for k in range(seed, seed + 400):
        spec, person = random_board_rider(k, kind)
        if spec.child == child:
            return Model("board", 6, spec.length, 0.5, person.height + spec.deck_top, spec, (person,)), person
    raise RuntimeError(f"no {kind} rider, child={child}")


def _loop_frames(mesh: ActorMesh, paint, top, travelled: np.ndarray, gait: np.ndarray, down: np.ndarray,
                 speed: np.ndarray, views=((90.0, 6.0), (35.0, 18.0)), size=(200, 220)) -> List[Image.Image]:
    """Frames of one rider going along at ``speed`` (the ground slides by), posed per frame."""
    frames, pics = [], []
    gone = np.concatenate([[0.0], np.cumsum(speed[:-1] / FPS)])
    rows = pose_rows(mesh, travelled, gait, down)
    for k in range(len(travelled)):
        body = posed(mesh, rows[k], paint, top)
        # Stripes on the ground, so that going along shows.
        stripes = []
        for c in np.arange(-1.2, 1.2, 0.4):
            z = (c - gone[k]) % 2.4 - 1.2
            stripes.append(ground(-0.6, 0.6, z, min(z + 0.08, 1.2), (0.52, 0.52, 0.50)))
        tris = np.concatenate([body, ground(-0.6, 0.6, -1.2, 1.2, PAVING)] + [s + [0, 0.004, 0, 0, 0, 0, 0, 0, 0, 0] for s in stripes])
        pics.append(tris)
    # Framed on the rider and the patch they ride over (every pose, so nothing is cut off).
    held = np.concatenate([pics[k][:len(pics[k]) - 6 * 6] for k in range(0, len(pics), max(1, len(pics) // 6))])
    bounds = [bounds_of(held, yaw, pitch) for yaw, pitch in views]
    for tris in pics:
        frames.append(_side_by_side([render(tris, size, yaw, pitch, bounds=b) for (yaw, pitch), b in zip(views, bounds)]))
    return frames


def rider_cards(kind: str, child: bool) -> List[str]:
    model, person = _rider_model(kind, child, 11 if child else 3)
    mesh, _ = mesh_of(model)
    spec = model.spec
    paint, top = spec.paint, (0.25, 0.30, 0.45)
    from src.sim.actors.boards import loop_length

    cards = []
    who = f"{'child' if child else 'adult'}, {person.height:.2f} m"
    loops = [("ride", 2)] if kind in POWERED else [("kick", 1), ("ride", 2)]
    for loop, gait in loops:
        metres = loop_length(spec, loop)
        seconds = metres / spec.cruise
        n = max(16, int(round(seconds * FPS)))
        p = np.arange(n) / n
        frames = _loop_frames(mesh, paint, top, p, np.full(n, gait), np.zeros(n), np.full(n, spec.cruise))
        label = {"kick": "a push and glide", "ride": "riding"}[loop]
        cards.append(_card(f"rider/{kind}/{'child' if child else 'adult'}/{loop}",
                           f"{LABEL[kind]}: {label} · {who} · loop {metres:.1f} m at {spec.cruise:.1f} m/s",
                           [_gif(frames, n / FPS)]))
    # Stopping: slowing to a stand, a foot down, and off again (as the traffic does it).
    seconds = 6.0
    n = int(seconds * FPS)
    t = np.arange(n) / FPS
    speed = np.interp(t, [0.0, 1.0, 2.2, 3.6, 5.0, 6.0], [spec.cruise, spec.cruise, 0.0, 0.0, 0.6 * spec.cruise, spec.cruise])
    gait = np.full(n, 1 if kind not in POWERED else 2)
    loop = np.where(gait == 1, loop_length(spec, "kick"), loop_length(spec, "ride"))
    travelled = np.cumsum(speed / FPS) / loop
    down = np.zeros(n)
    for k in range(1, n):
        lower = speed[k] < 0.5
        down[k] = np.clip(down[k - 1] + (1.0 if lower else -1.0) * 2.5 / FPS, 0.0, 1.0)
    frames = _loop_frames(mesh, paint, top, travelled, gait, down, speed)
    cards.append(_card(f"rider/{kind}/{'child' if child else 'adult'}/stop", f"{LABEL[kind]}: stopping, a foot down, "
                       f"and off again · {who}", [_gif(frames, seconds)]))
    return cards


def cyclist_stop_card() -> str:
    from src.sim.actors.people import random_cyclist
    from src.sim.traffic.sim import Model

    spec, rider = random_cyclist(5)
    mesh, _ = mesh_of(Model("cyclist", 6, spec.length, 0.6, 1.75, spec, (rider,), mass_kg=90.0))
    seconds = 6.0
    n = int(seconds * FPS)
    t = np.arange(n) / FPS
    speed = np.interp(t, [0.0, 1.0, 2.4, 3.6, 5.0, 6.0], [4.5, 4.5, 0.0, 0.0, 2.5, 4.5])
    down = np.zeros(n)
    for k in range(1, n):
        down[k] = np.clip(down[k - 1] + (1.0 if speed[k] < 0.5 else -1.0) * 2.5 / FPS, 0.0, 1.0)
    frames = _loop_frames(mesh, (0.7, 0.1, 0.1), (0.2, 0.3, 0.6), np.cumsum(speed / FPS), np.ones(n), down, speed,
                          size=(260, 220))
    return _card("rider/bicycle/stop", "bicycle: stopping with a foot down, and off again", [_gif(frames, seconds)])


# -- junk ---------------------------------------------------------------------------------------


def junk_cards(count: int) -> List[str]:
    from src.sim.debris import LEFT_ABOUT, make

    cards = []
    for name, kind in LEFT_ABOUT.items():
        pics = []
        rng = np.random.default_rng(5)
        for _ in range(count):
            item = make(kind, rng, (0.0, 0.0, 0.0), 0.6)
            tris = np.concatenate([item.mesh, ground(-0.9, 0.9, -0.9, 0.9, PAVING)])
            pics.append(render(tris, (200, 180), 35.0, 28.0))
        cards.append(_card(f"junk/{name}", f"{kind.name} left about: {name.replace('_', ' ')}", [_png(_side_by_side(pics))]))
    return cards


# -- recorded from the sim --------------------------------------------------------------------


def _sort_of(t, i: int) -> str:
    m = t.models[t.wmodel[i]]
    if m.kind == "board":
        return m.spec.kind
    return "bicycle" if m.kind == "cyclist" else "on foot"


def record_traffic(seed: int = 2, seconds: float = 240.0):
    """Run a town's sidewalks for ``seconds`` and keep every walker's every step."""
    import src.sim.traffic.sim as sim
    from src.sim.roads.world import build_world

    kinds = cycle(BOARD_KINDS)
    original = sim.board_model
    sim.board_model = lambda s, kind=None: original(s, next(kinds))      # each board in turn, for the review
    try:
        world = build_world(np.random.default_rng(seed), "town", buildings=False)
        t = sim.Traffic(world, sim.TrafficConfig(vehicles=0, walkers=90, walker_models=48), seed=seed)
    finally:
        sim.board_model = original
    pts = np.asarray(world.route.points)
    p0 = pts[len(pts) // 3]
    ego = sim.Ego(np.array([p0[0], 0.0, p0[1]]), np.zeros(3), 0.0)
    dt = 1.0 / 30.0
    keys = ("wx", "wy", "wz", "wyaw", "wspeed", "wstate", "wdir", "wgait", "wphase", "wodo", "wdown", "wleader")
    rec: Dict[str, List[np.ndarray]] = {k: [] for k in keys}
    for step in range(int(seconds / dt)):
        t.step(dt, step * dt, ego)
        for k in keys:
            rec[k].append(np.array(getattr(t, k), copy=True))
    return t, {k: np.asarray(v) for k, v in rec.items()}, dt


def _events(t, rec, dt) -> List[Tuple[str, str, int, int]]:
    """``(sort, what, walker, step)``: the first turn back and the first corner of each sort."""
    from src.sim.traffic.sim import CORNER_WAIT, WALK

    out, seen = [], set()
    steps = len(rec["wx"])
    lo, hi = int(4.0 / dt), steps - int(6.0 / dt)
    for i in range(t.wn):
        if t.wleader[i] >= 0:
            continue
        sort = _sort_of(t, i)
        for k in range(max(lo, 1), hi):
            st0, st1 = rec["wstate"][k - 1, i], rec["wstate"][k, i]
            if st0 == WALK and st1 == WALK and rec["wdir"][k - 1, i] != rec["wdir"][k, i]:
                what = "turns back"
            elif st0 == WALK and st1 == CORNER_WAIT:
                what = "stops at a corner, crosses"
            else:
                continue
            # Only where it is fast enough to see the slowing: on the move a few seconds before.
            if rec["wspeed"][k - int(3.0 / dt):k - int(1.5 / dt), i].max() < 0.6:
                continue
            # Not someone put down again far off (people are kept round the player: whoever is
            # left 230 m away is moved on ahead, out of sight), anywhere in the clip.
            a, b = k - int(3.5 / dt), k + int(5.5 / dt)
            if np.hypot(np.diff(rec["wx"][a:b, i]), np.diff(rec["wz"][a:b, i])).max() > 2.0:
                continue
            if (sort, what) not in seen:
                seen.add((sort, what))
                out.append((sort, what, i, k))
            break
    order = ["on foot", "bicycle"] + list(BOARD_KINDS)
    return sorted(out, key=lambda e: (order.index(e[0]), e[1]))


def traffic_clip(t, rec, dt, i: int, k: int, before: float = 3.5, after: float = 5.5) -> Tuple[str, str]:
    """A GIF, in real time, of walker ``i`` from ``before`` seconds before step ``k`` to ``after`` after."""
    model = t.models[t.wmodel[i]]
    mesh, _ = mesh_of(model)
    a, b = k - int(before / dt), k + int(after / dt)
    steps = np.arange(a, b, max(1, int(round(1.0 / (FPS * dt)))))
    cx, cy, cz = rec["wx"][k, i], rec["wy"][k, i], rec["wz"][k, i]
    cyclist = model.kind == "cyclist"
    travelled = np.where(cyclist, rec["wodo"][steps, i], rec["wphase"][steps, i])
    rows = pose_rows(mesh, travelled, rec["wgait"][steps, i], rec["wdown"][steps, i])
    paint = tuple(t.wtop[i]) if model.kind != "person" else tuple(t.wtop[i])
    bottom = tuple(t.wbottom[i])
    trail = _trail(np.column_stack([rec["wx"][a:b, i] - cx, rec["wz"][a:b, i] - cz]))
    xs, zs = rec["wx"][steps, i] - cx, rec["wz"][steps, i] - cz
    mx, mz = 0.5 * (xs.max() + xs.min()), 0.5 * (zs.max() + zs.min())
    reach = 0.5 * max(float(np.ptp(xs)), float(np.ptp(zs))) + 30.0
    floor = np.concatenate([ground(mx - reach, mx + reach, mz - reach, mz + reach, PAVING), _grid(mx, mz, reach)])
    frames_tris = []
    for s, row in zip(steps, rows):
        body = posed(mesh, row, paint, bottom)
        body = placed(body, rec["wx"][s, i] - cx, rec["wy"][s, i] - cy, rec["wz"][s, i] - cz, rec["wyaw"][s, i])
        frames_tris.append(np.concatenate([body, floor, trail]))
    # The camera follows them, a few metres round (the paving's joints show them going along).
    near = 3.2 if model.kind == "person" else 4.0
    views = ((30.0, 32.0), (120.0, 14.0))
    frames = []
    for tris, x, z in zip(frames_tris, xs, zs):
        box = np.array([[x - near, 0, z - near], [x + near, 1.9, z + near], [x - near, 0, z + near],
                        [x + near, 0, z - near]], dtype=float)
        bounds = [bounds_of(np.column_stack([box, np.zeros((4, 7))]), yaw, pitch) for yaw, pitch in views]
        frames.append(_side_by_side([render(tris, (300, 260), yaw, pitch, bounds=bd) for (yaw, pitch), bd in zip(views, bounds)]))
    speeds = rec["wspeed"][a:b, i]
    meta = f"top speed {speeds.max():.1f} m/s · slowest {speeds.min():.2f} m/s · {len(frames)} frames, real time"
    return _gif(frames, len(frames) / FPS), meta


def animal_clips(seconds: float = 5.0) -> List[str]:
    """Animals told to go back the way they came: they turn round where they stand, stepping."""
    from src.sim.roads.world import build_world
    from src.sim.wildlife import WANDER, Wildlife

    world = build_world(np.random.default_rng(3), "country", buildings=False)
    w = Wildlife.of(world, 3, "many")
    cards = []
    if w is None:
        return cards
    done = set()
    dt = 1.0 / 30.0
    for i in range(w.n):
        species = w.species[i]
        if w.bird[i] or species in done or len(done) >= 6:
            continue
        mesh = animal_mesh(w.specs[w.model[i]])
        length = float(np.ptp(mesh.vertices[:, 2]))
        if length < 0.4:
            continue                                      # (a frog or a turtle: too small to see turn)
        done.add(species)
        # Told to go back the way it came, slowly, from standing.
        w.state[i], w.speed[i] = WANDER, 0.0
        back = float(w.yaw[i]) + math.pi
        w.tx[i], w.tz[i] = w.x[i] + 12.0 * math.sin(back), w.z[i] + 12.0 * math.cos(back)
        w.heading[i] = back
        w.want[i] = float(w.temper[i].walk)
        w.timer[i] = 30.0
        cx, cy, cz = float(w.x[i]), float(w.y[i]), float(w.z[i])
        spec = w.specs[w.model[i]]
        frames_tris, xs, zs = [], [], []
        for step in range(int(seconds / dt)):
            w.state[i], w.want[i] = WANDER, float(w.temper[i].walk)
            w._move(np.array([i]), dt)
            w._gait(np.array([i]))
            w.tick += 1
            w.time += dt
            if step % 2:
                continue
            row = pose_rows(mesh, np.array([w.phase[i]]), np.array([w.gait[i]]))[0]
            body = posed(mesh, row, spec.coat, spec.marking)
            xs.append(float(w.x[i]) - cx)
            zs.append(float(w.z[i]) - cz)
            frames_tris.append(placed(body, xs[-1], 0.0, zs[-1], float(w.yaw[i])))
        mx, mz = 0.5 * (max(xs) + min(xs)), 0.5 * (max(zs) + min(zs))
        reach = 0.5 * max(float(np.ptp(xs)), float(np.ptp(zs))) + 2.0 * length + 3.0
        floor = np.concatenate([ground(mx - reach, mx + reach, mz - reach, mz + reach, GRASS), _trail(np.column_stack([xs, zs]))])
        near = 1.2 * length + 1.0
        frames = []
        for tris, x, z in zip(frames_tris, xs, zs):
            box = np.array([[x - near, 0, z - near], [x + near, length, z + near], [x - near, 0, z + near],
                            [x + near, 0, z - near]], dtype=float)
            bounds = bounds_of(np.column_stack([box, np.zeros((4, 7))]), 30.0, 30.0)
            frames.append(render(np.concatenate([tris, floor]), (320, 260), 30.0, 30.0, bounds=bounds))
        cards.append(_card(f"animal/{species}/turn", f"{species.replace('_', ' ')}: told to go back the way it came",
                           [_gif(frames, len(frames) / FPS)]))
    return cards


def build_page(count: int = 3) -> str:
    count = max(1, int(count))
    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        "<title>Rider review</title>",
        "<meta name='claude:search' content='A review sheet for a driving simulator: low-poly kick scooters, electric "
        "scooters, skateboards and one-wheels with adult and child riders, their animation loops, scooters left as "
        "junk, and clips from the traffic of people, cyclists, riders and animals stopping and turning round. Each "
        "picture has a feedback box, and the notes can be copied together.'>",
        f"<style>{CSS}{EXTRA_CSS}</style></head><body>",
        "<h1>Scooters, boards, riders, and turning round</h1>",
        "<div class='top'><p>Everything plays in real time, posed as the game draws it. Type feedback under anything, "
        "then copy it all. Each id names what it is.</p>",
        "<textarea id='general' placeholder='General notes' style='height:70px'></textarea>",
        "<p><button type='button' onclick='copyAll()'>Copy all feedback</button><span id='status'></span></p>",
        "<textarea id='out' readonly></textarea></div>",
        "<p><a href='#boards'>boards</a> · <a href='#riders'>riders</a> · <a href='#junk'>junk</a> · "
        "<a href='#traffic'>stopping and turning (traffic)</a> · <a href='#animals'>animals turning</a></p>",
        "<h2 id='boards'>Boards</h2>",
        f"<div class='grid boards'>{''.join(board_cards(count))}</div>",
        "<h2 id='riders'>Riders</h2><p class='note'>Each loop from the side and three quarters, the ground sliding by "
        "at the rider's speed. Kick scooters and skateboards push and glide; electric scooters and one-wheels are "
        "ridden. Stopped, a foot goes down.</p>",
    ]
    for kind in BOARD_KINDS:
        cards = []
        for child in ((False, True) if kind != "onewheel" else (False,)):
            cards += rider_cards(kind, child)
        parts.append(f"<h3>{LABEL[kind]}</h3><div class='grid loops'>{''.join(cards)}</div>")
    parts.append(f"<h3>bicycle</h3><div class='grid loops'>{cyclist_stop_card()}</div>")
    parts.append(f"<h2 id='junk'>Left about (junk)</h2><div class='grid wide'>{''.join(junk_cards(count))}</div>")
    cards, shown = [], set()
    # A few towns, until someone of every sort has turned back (each run has only so many riders).
    for seed in (2,):
        t, rec, dt = record_traffic(seed)
        for sort, what, i, k in _events(t, rec, dt):
            if (sort, what) in shown:
                continue
            shown.add((sort, what))
            gif, meta = traffic_clip(t, rec, dt, i, k)
            cards.append((sort, what, _card(f"traffic/{sort.replace(' ', '_')}/{what.split(',')[0].replace(' ', '_')}",
                                            f"{sort}: {what} · {meta}", [gif])))
        if all((sort, "turns back") in shown for sort in ["on foot", "bicycle"] + list(BOARD_KINDS)):
            break
    order = ["on foot", "bicycle"] + list(BOARD_KINDS)
    cards = [c for _, _, c in sorted(cards, key=lambda e: (order.index(e[0]), e[1]))]
    parts.append("<h2 id='traffic'>Stopping and turning round (from the traffic)</h2><p class='note'>Recorded from "
                 "the town's sidewalks, from above and from the side; the dark line is the way they went. Nobody "
                 "should go backwards, turn about in an instant, or stop or start dead.</p>")
    parts.append(f"<div class='grid wide'>{''.join(cards)}</div>")
    parts.append("<h2 id='animals'>Animals turning round</h2>")
    parts.append(f"<div class='grid loops'>{''.join(animal_clips())}</div>")
    parts.append(f"<script>{JS}</script></body></html>")
    return "".join(parts)


def write_page(path="debug/rider_review.html", count: int = 3) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_page(count=count), encoding="utf-8")
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="debug/rider_review.html")
    parser.add_argument("--count", type=int, default=3, help="seeds of each board")
    args = parser.parse_args(argv)
    out = write_page(args.out, count=args.count)
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

"""Where a frame's time goes.

    python -m tools.frame_profile --world town
    python -m tools.frame_profile --world town --scenes base,everything --stages
    python -m tools.frame_profile --world town --scenes everything --functions 40

Drives a world with the built-in controller (S in the game) through a set of
scenes - the plain one, then one feature changed at a time, then everything
at once - and times every frame as the game runs it: one step of 1/60 s (five
physics steps at 300 Hz), traffic, and the picture at the size given.  A frame
has 16.7 ms at 60 frames a second.  No window is opened.

Each scene starts the same drive again, so the scenes are of the same road.
The first table is the whole frame; ``--stages`` adds each part's share (the
processor's time in it, then the time with the graphics card made to finish
the part before the next starts); ``--functions N`` lists the N functions the
processor spent longest in.
"""

from __future__ import annotations

import argparse
import cProfile
import json
import os
import pstats
import time
from typing import Dict, List, Optional

BUDGET_MS = 1000.0 / 60.0

# What each scene changes from the plain one: ``cfg`` when the world is made,
# the rest once it is running.
SCENES: Dict[str, dict] = {
    "base": {},
    "no-traffic": {"cfg": {"traffic": None}},
    "solid-car": {"car_wire": False},
    "wireframe": {"render_mode": 0},
    "inside": {"camera_mode": 2, "car_wire": False},
    "rain": {"cfg": {"weather": "wet", "precipitation": "rain", "precipitation_strength": 1.0}},
    "night": {"cfg": {"sun_time_hours": 23.0}},
    "lidar": {"show_ranging": True},
    "snow": {"cfg": {"terrain": "snow", "frozen": False}},
    "frozen": {"cfg": {"terrain": "snow", "frozen": True}},
    "trail": {"cfg": {"road_type": "dirt_trail", "weather": "wet"}},
    "everything": {"cfg": {"weather": "wet", "precipitation": "rain", "precipitation_strength": 1.0,
                           "sun_time_hours": 23.0},
                   "car_wire": False, "show_ranging": True},
}

# (owner, method, label, parent).  The owner is looked up on the environment
# when the scene starts; a missing one is left out.
STAGES = (
    ("", "_advance_once", "step", None),
    ("car", "update", "car physics (300 Hz)", "step"),
    ("skidmarks", "step", "skid marks", "step"),
    ("_planner", "update_merge", "driving line", "step"),
    ("_planner", "update_speed_plan", "speed plan", "step"),
    ("", "_build_snapshot", "telemetry", "step"),
    ("_controller", "step", "controller", "step"),
    ("wind_system", "update", "wind", "step"),
    ("", "_step_traffic", "traffic and crashes", "step"),
    ("", "_render", "draw", None),
    ("", "_ranging_overlay", "lidar and radar", "draw"),
    ("render_ctx", "clear", "clear and sky", "draw"),
    ("render_ctx", "render_terrain", "ground and road", "draw"),
    ("", "_render_driving_line", "green line", "draw"),
    ("render_ctx", "render_skid_marks", "skid marks drawn", "draw"),
    ("render_ctx", "render_lit_mesh", "bridges and walls", "draw"),
    ("", "_render_signals", "signals", "draw"),
    ("render_ctx", "render_signs", "sign posts", "draw"),
    ("", "_signs_in_view", "signs in view", "draw"),
    ("render_ctx", "render_billboards", "sign faces", "draw"),
    ("building_renderer", "draw", "buildings", "draw"),
    ("plant_renderer", "draw", "plants", "draw"),
    ("", "_draw_traffic", "traffic drawn", "draw"),
    ("water_renderer", "draw", "water", "draw"),
    ("lamp_glow", "draw_halos", "lamp halos", "draw"),
    ("render_ctx", "render_car_solid", "car body", "draw"),
    ("render_ctx", "render_car", "car lines", "draw"),
    ("render_ctx", "render_weather", "weather", "draw"),
    ("render_ctx", "render_debug_lines", "lidar dots", "draw"),
    ("", "_draw_hud", "hud", "draw"),
)


class Stages:
    """Times the parts of a frame by standing in for the methods that do them."""

    def __init__(self) -> None:
        self.spent: Dict[str, float] = {}
        self.calls: Dict[str, int] = {}
        self.finish = None          # the graphics context's finish, when each part is to be waited for
        self._undo: List[tuple] = []

    def wrap(self, owner, method: str, label: str, drawn: bool) -> None:
        inner = getattr(owner, method, None)
        if inner is None:
            return
        spent, calls = self.spent, self.calls
        spent.setdefault(label, 0.0)
        calls.setdefault(label, 0)

        def run(*args, **kwargs):
            start = time.perf_counter()
            try:
                return inner(*args, **kwargs)
            finally:
                if drawn and self.finish is not None:
                    self.finish()
                spent[label] += time.perf_counter() - start
                calls[label] += 1

        had = method in vars(owner)
        self._undo.append((owner, method, inner if had else None))
        setattr(owner, method, run)

    def attach(self, env) -> None:
        for owner_name, method, label, parent in STAGES:
            owner = env if not owner_name else getattr(env, owner_name, None)
            if owner is not None:
                self.wrap(owner, method, label, drawn=parent == "draw")

    def detach(self) -> None:
        for owner, method, inner in reversed(self._undo):
            if inner is None:
                delattr(owner, method)
            else:
                setattr(owner, method, inner)
        self._undo.clear()

    def clear(self) -> None:
        for label in self.spent:
            self.spent[label] = 0.0
            self.calls[label] = 0


def _start(env, seed: int, scene: dict, base_cfg: dict):
    """The drive begun again for ``scene``, with the controller driving."""
    from src.controllers.pid import PIDDriveController

    env.cfg.clear()
    env.cfg.update(base_cfg)
    env.cfg.update(scene.get("cfg", {}))
    env.reset(seed=seed)
    env.init_renderer()
    controller = PIDDriveController()
    controller.attach(env)
    env.attach_controller(controller)
    controller.enable()
    for name in ("car_wire", "render_mode", "camera_mode", "show_ranging"):
        if name in scene:
            setattr(env, name, scene[name])
    return controller


def _frames(env, count: int, finish) -> "list[float]":
    times = []
    for _ in range(count):
        start = time.perf_counter()
        env.step(None, [])
        finish()
        times.append(time.perf_counter() - start)
    return times


def run_scene(env, seed: int, name: str, base_cfg: dict, seconds: float, warm: float, stages: bool,
              functions: int) -> dict:
    import numpy as np

    scene = SCENES[name]
    _start(env, seed, scene, base_cfg)
    finish = env.render_ctx.ctx.finish
    _frames(env, int(warm * 60), finish)
    count = int(seconds * 60)

    # The frame as the game runs it, with one part timed inside the other.
    watch = Stages()
    watch.attach(env)
    profile = cProfile.Profile() if functions else None
    if profile:
        profile.enable()
    times = np.array(_frames(env, count, finish)) * 1000.0
    if profile:
        profile.disable()
    cpu = {label: 1000.0 * value / count for label, value in watch.spent.items()}
    calls = {label: value / count for label, value in watch.calls.items()}
    row = {
        "scene": name, "frames": count,
        "mean": float(times.mean()), "p50": float(np.percentile(times, 50)), "p95": float(np.percentile(times, 95)),
        "p99": float(np.percentile(times, 99)), "worst": float(times.max()),
        "late": float((times > BUDGET_MS).mean() * 100.0),
        "speed": float(np.linalg.norm(env.car.body.vel)),
        "traffic": env.traffic.summary() if env.traffic is not None else {},
        "cpu": cpu, "calls": calls, "times": [round(float(t), 2) for t in times],
    }
    if stages:
        # Again over the road that follows, the graphics card made to finish each part.
        watch.clear()
        watch.finish = finish
        _frames(env, count, finish)
        row["gpu"] = {label: 1000.0 * value / count for label, value in watch.spent.items()}
    watch.detach()
    if profile:
        row["profile"] = profile
    return row


def _print_stages(row: dict) -> None:
    cpu, gpu, calls = row["cpu"], row.get("gpu", {}), row["calls"]
    print(f"\n  {row['scene']}: each part of a frame, in ms  "
          f"(alone = the processor's time; waited = with the graphics card finishing it)")
    print(f"  {'part':<26}{'alone':>8}{'waited':>8}{'calls':>7}")
    for parent in ("step", "draw"):
        print(f"  {parent:<26}{cpu.get(parent, 0.0):>8.2f}{gpu.get(parent, 0.0):>8.2f}{calls.get(parent, 0):>7.1f}")
        parts = [(label, cpu.get(label, 0.0)) for _o, _m, label, p in STAGES if p == parent and label in cpu]
        order = sorted(parts, key=lambda item: -max(item[1], gpu.get(item[0], 0.0)))
        for label, value in order:
            if max(value, gpu.get(label, 0.0)) < 0.005:
                continue
            print(f"    {label:<24}{value:>8.2f}{gpu.get(label, 0.0):>8.2f}{calls.get(label, 0):>7.1f}")
        rest = cpu.get(parent, 0.0) - sum(value for _label, value in parts)
        print(f"    {'(the rest)':<24}{rest:>8.2f}")


def _print_functions(row: dict, count: int) -> None:
    stats = pstats.Stats(row["profile"])
    frames = row["frames"]
    rows = []
    for (path, line, func), (_cc, calls, own, total, _callers) in stats.stats.items():
        where = path.split("spinout/")[-1].split("site-packages/")[-1]
        rows.append((own, total, calls, f"{where}:{line} {func}"))
    print(f"\n  {row['scene']}: where the processor's time went, ms a frame (measuring slows the frame itself)")
    print(f"  {'own':>7}{'with calls':>12}{'calls':>9}  function")
    for own, total, calls, where in sorted(rows, reverse=True)[:count]:
        print(f"  {1000.0 * own / frames:>7.3f}{1000.0 * total / frames:>12.3f}{calls / frames:>9.1f}  {where}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--world", default="town", help="town, country, interchange or crossroad")
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=15.0, help="of driving timed in each scene")
    parser.add_argument("--warm", type=float, default=5.0, help="seconds driven before the timing starts")
    parser.add_argument("--size", default="1920x1200", help="of the picture")
    parser.add_argument("--traffic", type=float, default=1.0, help="how busy the roads are, 0 to 1")
    parser.add_argument("--scenes", default=",".join(SCENES), help="comma separated, of: " + ", ".join(SCENES))
    parser.add_argument("--stages", action="store_true", help="each part's share of the frame")
    parser.add_argument("--functions", type=int, default=0, help="list this many of the slowest functions")
    parser.add_argument("--json", help="write the figures, with every frame's time, to this file")
    args = parser.parse_args()

    os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame

    from src.sim.environment import Environment

    width, height = (int(part) for part in args.size.lower().split("x"))
    pygame.init()
    pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
    pygame.display.set_mode((width, height), pygame.OPENGL | pygame.DOUBLEBUF)
    base_cfg = {"seed": args.seed, "world": args.world, "weather": "dry", "sun_time_hours": 12.0,
                "render_fps": 60, "physics_hz": 300, "realtime": False, "collisions": True,
                "traffic": {"density": args.traffic} if args.traffic else None}
    env = Environment(dict(base_cfg), mode="eval")

    rows: List[dict] = []
    print(f"{args.world} (seed {args.seed}) at {width} x {height}; a frame has {BUDGET_MS:.1f} ms")
    print(f"{'scene':<12}{'mean ms':>9}{'median':>8}{'95%':>7}{'99%':>7}{'worst':>7}{'late %':>8}{'fps':>6}"
          f"{'step':>7}{'draw':>7}{'vehicles':>10}{'people':>8}")
    for name in args.scenes.split(","):
        row = run_scene(env, args.seed, name, base_cfg, args.seconds, args.warm, args.stages, args.functions)
        rows.append(row)
        traffic = row["traffic"]
        print(f"{name:<12}{row['mean']:>9.1f}{row['p50']:>8.1f}{row['p95']:>7.1f}{row['p99']:>7.1f}"
              f"{row['worst']:>7.1f}{row['late']:>8.1f}{1000.0 / row['mean']:>6.0f}"
              f"{row['cpu'].get('step', 0.0):>7.1f}{row['cpu'].get('draw', 0.0):>7.1f}"
              f"{traffic.get('vehicles', 0):>10}{traffic.get('people', 0):>8}", flush=True)
    for row in rows:
        if args.stages:
            _print_stages(row)
        if args.functions:
            _print_functions(row, args.functions)
    if args.json:
        with open(args.json, "w") as out:
            json.dump([{key: value for key, value in row.items() if key != "profile"} for row in rows], out)
    pygame.display.quit()


if __name__ == "__main__":
    main()

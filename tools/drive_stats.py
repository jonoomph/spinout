"""Drive many whole routes with the built-in driver and count how they end.

    python -m tools.drive_stats --seeds 0-999 --workers 16 --out debug/stats/run1
    python -m tools.drive_stats --seeds 17 --one          # one drive, here, its result printed

Each seed is driven, as the game would (its world, traffic and weather), in a
process of its own, with no pictures made, until the drive is over: the end of
the route, a crash, the car off the map, standing still for a minute, or the
time limit.  ``OUT/<seed>.json`` says how, with the crash (what, whose fault,
how fast) and the last seconds before it.  Run again, it goes on with the seeds
not yet done.  ``OUT/summary.txt`` tallies the lot.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ONE_THREAD = {name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
STUCK_FOR = 60.0            # s standing still away from the end of the route
LONGEST = 1200.0            # s


def seeds_of(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        first, _, last = part.strip().partition("-")
        out.extend(range(int(first), int(last or first) + 1))
    return list(dict.fromkeys(out))


def drive_one(seed: int, render: bool = True, longest: float = LONGEST) -> dict:
    """Drive ``seed`` to its end; what happened."""
    os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    sys.path.insert(0, str(ROOT))
    from src import one_thread  # noqa: F401
    import numpy as np

    from src.controllers.pid import PIDDriveController
    from src.game import DEFAULT_GAME_ENV_CFG
    from src.sim.environment import Environment

    began = time.perf_counter()
    cfg = {**DEFAULT_GAME_ENV_CFG, "seed": seed, "realtime": False}
    if render:
        import pygame

        pygame.init()
        pygame.display.set_mode((320, 200), pygame.OPENGL | pygame.DOUBLEBUF)
    env = Environment(cfg, mode="eval")
    env.reset(seed=seed)
    if render:
        env.init_renderer()
        env.skip_render = True
    controller = PIDDriveController()
    controller.attach(env)
    env.attach_controller(controller)
    controller.enable()

    recent: deque = deque(maxlen=60)          # the last 6 s, ten times a second
    next_sample = 0.0
    still, ended, info = 0.0, "time_limit", {}
    struck = Counter()
    while env.time < longest:
        _, _, terminated, truncated, info = env.step(None, [])
        for strike in info.get("struck", ()):
            struck[strike.get("kind", "?")] += 1
        body = env.car.body
        speed = float(np.linalg.norm(body.vel))
        if env.time >= next_sample:
            next_sample += 0.1
            proj = env._planner._last_projection
            recent.append({
                "t": round(float(env.time), 2), "v": round(speed, 2),
                "s": None if proj is None else round(float(proj[0]), 1),
                "lat": None if proj is None else round(float(proj[1]), 2),
                "steer": round(float(env.car.steer), 3), "thr": round(float(env.car.accel), 2),
                "brk": round(float(env.car.brake), 2),
                "why": _status(env),
            })
        if terminated or truncated:
            ended = info.get("reason", "?")
            break
        still = still + env.dt if speed < 0.2 else 0.0
        if still >= STUCK_FOR:
            ended = "stuck"
            break
    proj = env._planner._last_projection
    route_len = float(env.world.route.length)
    out = {
        "seed": seed, "ended": ended, "world": env.world.network.template,
        "weather": getattr(env, "weather", None), "precipitation": getattr(env, "precipitation", None),
        "road_type": getattr(env, "road_type", None), "terrain": env.cfg.get("terrain"),
        "time": round(float(env.time), 2), "distance_m": round(float(env.distance_m), 1),
        "route_m": round(route_len, 1), "progress": None if proj is None else round(float(proj[0]) / route_len, 3),
        "struck": dict(struck), "wall_s": round(time.perf_counter() - began, 1),
        "traffic": info.get("traffic"),
        "stops": stops_made(env), "violations": env.violations,
    }
    if ended == "crash" and getattr(env, "crash", None):
        crash = dict(env.crash)
        crash["position"] = [round(float(x), 2) for x in crash.get("position") or ()]
        crash["speed"] = round(float(crash.get("speed") or 0.0), 2)
        out["crash"] = crash
        out["car_speed"] = round(float(np.linalg.norm(env.car.body.vel)), 2)
        out["car_pos"] = [round(float(env.car.body.pos[0]), 2), round(float(env.car.body.pos[2]), 2)]
    if ended != "route_end":
        out["last"] = list(recent)
        out["around"] = around(env)
        out["road"] = road_here(env)
    return out


def stops_made(env) -> dict:
    """The stop signs and lights of the route the car has passed, and how many of each it ran."""
    out = {}
    for kind in ("stop_sign", "signal"):
        passed = [p for p in env._planner.stops if p.kind == kind and p.cleared]
        out[kind] = {"passed": len(passed), "ran": sum(1 for p in passed if p.ran)}
    return out


def road_here(env) -> dict:
    """The road nearest the car at the end: lanes, one way or not, widths."""
    import numpy as np

    pos = np.array([float(env.car.body.pos[0]), float(env.car.body.pos[2])])
    best, spec, eid = np.inf, None, None
    for edge in env.world.network.edges.values():
        pts = np.asarray([(p[0], p[-1]) if len(p) > 2 else p for p in edge.path], dtype=float).reshape(-1, 2)
        if len(pts) < 2:
            continue
        a, b = pts[:-1], pts[1:]
        ab = b - a
        t = np.clip(np.einsum("ij,ij->i", pos - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-9), 0, 1)
        d = float(np.min(np.hypot(*(a + ab * t[:, None] - pos).T)))
        if d < best:
            best, spec, eid = d, edge.spec, edge.id
    if spec is None:
        return {}
    return {"edge": int(eid), "off_m": round(best, 1), "lanes": int(spec.lanes), "one_way": bool(spec.one_way),
            "lane_width": round(float(spec.lane_width), 2), "class": spec.road_class,
            "shoulder": round(float(spec.shoulder), 2)}


KINDS = {4: "vehicle", 5: "person", 6: "cyclist", 7: "thing", 9: "animal"}


def around(env, reach: float = 30.0) -> list:
    """What is near the car at the end: each in the car's frame (ahead, left), nearest first."""
    import math

    import numpy as np

    from src.sim.truth import boxes_of

    boxes = boxes_of(env)
    if boxes is None:
        return []
    body = env.car.body
    fwd = body.rot.rotate(np.array([0.0, 0.0, 1.0]))
    yaw = math.atan2(fwd[0], fwd[2])
    f = np.array([math.sin(yaw), math.cos(yaw)])
    left = np.array([f[1], -f[0]])
    d = np.column_stack([boxes["x"] - body.pos[0], boxes["z"] - body.pos[2]])
    dist = np.hypot(d[:, 0], d[:, 1])
    rows = []
    traffic = env.traffic
    for j in np.argsort(dist):
        if dist[j] > reach or len(rows) >= 12:
            break
        row = {"kind": KINDS.get(int(boxes["klass"][j]), int(boxes["klass"][j])), "uid": int(boxes["uid"][j]),
               "ahead": round(float(d[j] @ f), 1), "left": round(float(d[j] @ left), 1),
               "v": round(float(np.hypot(boxes["vx"][j], boxes["vz"][j])), 2),
               "rel_yaw_deg": round(math.degrees((float(boxes["yaw"][j]) - yaw + math.pi) % (2 * math.pi) - math.pi)),
               "half_len": round(float(boxes["half_len"][j]), 2), "parked": float(boxes["parked"][j])}
        if traffic is not None and int(boxes["klass"][j]) == 4 and traffic.n:
            i = np.flatnonzero(traffic.uid == boxes["uid"][j])
            if i.size:
                i = int(i[0])
                for name in ("stuck", "at_line", "stop_mode", "lead_gap", "lat", "swerve", "pushy"):
                    value = getattr(traffic, name, None)
                    if value is not None:
                        row[name] = round(float(value[i]), 2)
        debris = getattr(env, "debris", None)
        if row["kind"] == "thing" and debris is not None and 300000 <= row["uid"] < 400000:
            item = debris.items[row["uid"] - 300000]
            row.update(what=item.kind, height=round(float(item.height), 2), half_wid=round(float(item.half_wid), 2),
                       where=item.where)
        rows.append(row)
    return rows


def _status(env) -> str:
    """The HUD's line about what the driver is doing, if it can be had."""
    try:
        return env._plan_hud() or ""
    except Exception as error:   # pragma: no cover - only for the record
        return f"? {error}"
    return ""


def run(seeds: list[int], out: Path, workers: int, longest: float = LONGEST) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    results: dict = {}

    def one(seed: int) -> dict:
        path = out / f"{seed}.json"
        if path.exists():
            return json.loads(path.read_text())
        cmd = [sys.executable, "-m", "tools.drive_stats", "--one", "--seeds", str(seed), "--seconds", str(longest)]
        done = subprocess.run(cmd, cwd=ROOT, env={**os.environ, **ONE_THREAD},
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if done.returncode != 0:
            result = {"seed": seed, "ended": "error", "error": (done.stderr or done.stdout)[-2000:]}
        else:
            result = json.loads(done.stdout.strip().splitlines()[-1])
        path.write_text(json.dumps(result))
        return result

    began = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        waiting = {pool.submit(one, seed): seed for seed in seeds}
        for n, future in enumerate(as_completed(waiting), 1):
            r = results[waiting[future]] = future.result()
            crash = r.get("crash") or {}
            print(f"[{n}/{len(seeds)} {time.perf_counter() - began:.0f}s] {r['seed']}: {r['ended']} "
                  f"{crash.get('kind', '')} {crash.get('fault', '')} {r.get('wall_s', '')}", flush=True)
    summary = summarize(results.values())
    (out / "summary.txt").write_text(summary)
    print(summary)
    return results


def summarize(results) -> str:
    results = list(results)
    n = len(results)
    lines = [f"{n} drives"]
    ends = Counter(r["ended"] for r in results)
    for k, v in ends.most_common():
        lines.append(f"  {k:<12}{v:>6}  {100.0 * v / n:5.1f}%")
    crashes = [r for r in results if r.get("crash")]
    faults = Counter(r["crash"]["fault"] for r in crashes)
    lines.append("crashes by fault:")
    for k, v in faults.most_common():
        lines.append(f"  {k:<14}{v:>5}  {100.0 * v / n:5.1f}% of drives")
    kinds = Counter((r["crash"]["kind"], r["crash"]["fault"]) for r in crashes)
    lines.append("crashes by kind and fault:")
    for (k, f), v in kinds.most_common():
        lines.append(f"  {k:<10}{f:<14}{v:>5}")
    for kind, name in (("stop_sign", "stop signs"), ("signal", "lights")):
        made = [r["stops"][kind] for r in results if r.get("stops")]
        lines.append(f"{name}: {sum(m['passed'] for m in made)} passed, {sum(m['ran'] for m in made)} run")
    ran = [v for r in results for v in r.get("violations") or ()]
    for kind, name in (("stop_sign", "stop signs"), ("red_light", "red lights")):
        mine = [v for v in ran if v["kind"] == kind]
        lines.append(f"{name} charged: {len(mine)} ({sum(not v['seen'] for v in mine)} never seen), cost {sum(v['penalty'] for v in mine):.0f}")
    miles = sum(r.get("distance_m", 0.0) for r in results) / 1609.344
    hours = sum(r.get("time", 0.0) for r in results) / 3600.0
    lines.append(f"{miles:.0f} miles, {hours:.1f} h driven")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", type=seeds_of, default=seeds_of("0-9"))
    parser.add_argument("--out", type=Path, default=Path("debug/stats"))
    parser.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) // 2, 1))
    parser.add_argument("--seconds", type=float, default=LONGEST, help="the longest a drive may go on")
    parser.add_argument("--one", action="store_true", help="drive the one seed here and print its result")
    args = parser.parse_args()
    if args.one:
        print(json.dumps(drive_one(args.seeds[0], longest=args.seconds)))
        return 0
    run(args.seeds, args.out, args.workers, args.seconds)
    return 0


if __name__ == "__main__":
    sys.exit(main())

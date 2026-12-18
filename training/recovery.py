"""Seeded recovery drills on generated empty roads, with separate recurrent state per placement."""

import math
from pathlib import Path

import numpy as np

from .sim import FPS, model_controller, open_env, run_many

KINDS = ("center", "lane", "across_in", "across_out", "shoulder_in", "shoulder_out")
BASE = Path("training/runs/trajectory-test/step-500.onnx")
OUT = Path("training/runs/recovery")


def spot_for(env, kind, rng):
    from src.sim.place import Spot, way_back

    planner = env._planner
    route = env.world.route
    station = planner._last_projection[0]
    side = env.world.convention.side_sign
    speed = abs(env._telemetry.state.v_ego)
    if speed < 2 or planner.lane_move is not None:
        return None
    for _ in range(12):
        if kind in ("center", "lane"):
            offset = rng.uniform(.15, .55) if kind == "center" else rng.uniform(.6, 1.25)
            left = rng.choice([-1., 1.]) * offset
            turn = rng.uniform(-2., 2.) if kind == "center" else rng.uniform(-5., 5.)
            v = min(speed, rng.uniform(6., 15.))
        else:
            shoulder = kind.startswith("shoulder")
            room = np.interp(station, route.s, route.kerb_room if shoulder else route.far_room)
            if not np.isfinite(room) or room < 2.:
                return None
            offset = room - rng.uniform(.45, .95) if shoulder else rng.uniform(1.2, max(1.3, room - 1.1))
            left = (side if shoulder else -side) * offset
            turn = math.copysign(rng.uniform(5., 18.), left) * (1 if kind.endswith("out") else -1)
            v = rng.uniform(3., 6.)
        spot = Spot(float(left), float(turn), float(v))
        reason = way_back(env, spot)
        # Deliberately straddle the pavement edge in empty scenes. The outcome gate
        # below rejects collisions, violations and unsuccessful returns.
        if not reason or (kind.startswith("shoulder") and reason == "off the paving on its own side"):
            return spot
    return None


def recovered(trace, failed):
    # Require the final second within 40 cm and 5 degrees, moving forward.
    tail = trace[-int(FPS):]
    return bool(not failed and len(tail) == FPS and
                all(d <= .4 and h <= math.radians(5) and v > 1 for d, h, v in tail))


def drill(path, seed, kinds, expert, pixels=False):
    from src.sim.place import put

    env = open_env(seed, "country")
    rows, trace, results = [], [], []
    images = []
    collecting = False

    def step(driver, telemetry, manual):
        if not collecting:
            return driver.command(telemetry, manual)
        if expert:
            command, y = driver.expert_sample(telemetry, manual, pixels=pixels)
            if pixels:
                images.append(driver.pixels)
            rows.append((driver.features, y))
        else:
            command = driver.command(telemetry, manual)
        return command

    driver = model_controller(str(path), lesson=step)
    env.attach_controller(driver)
    driver.enable()
    driver.expert, driver.expert_until = True, math.inf
    done = False

    def advance():
        nonlocal done
        _, _, ended, truncated, _ = env.step(None, [])
        done = ended or truncated or bool(env.violations) or bool(env.crash)

    for kind in kinds:
        rng = np.random.default_rng([seed, KINDS.index(kind)])
        spot = None
        until = env.time + (4 if not results else .5)
        while not done and env.time < until - 1e-8:
            advance()
        for _ in range(16):
            if done:
                break
            spot = spot_for(env, kind, rng)
            if spot:
                break
            for _ in range(round(.5 / env.dt)):
                advance()
                if done:
                    break
        if done:
            break
        if spot is None:
            continue
        put(env, spot)
        driver.expert = expert
        driver.expert_until = math.inf
        rows.clear()
        images.clear()
        trace.clear()
        collecting = True
        start = env.time
        while not done and env.time < start + 8 - 1e-8:
            advance()
            if env._controller_timer == 0.:
                t = env._telemetry
                trace.append((abs(t.target.road_lateral_error), abs(t.target.road_heading_error), t.state.v_ego))
        collecting = False
        ok = recovered(trace, done)
        entry = dict(seed=seed, kind=kind, spot=vars(spot), start=start, recovered=ok,
                     error=float(np.mean([p[0] for p in trace[-int(FPS):]])) if trace else None,
                     crash=bool(env.crash), violations=len(env.violations))
        entry["offset_2s"] = float(trace[int(2 * FPS) - 1][0]) if len(trace) >= 2 * FPS else None
        if expert and ok:
            x, y = zip(*rows)
            entry["episode"] = dict(x=np.stack(x), y=np.asarray(y, dtype="f"))
            if pixels:
                entry["episode"]["images"] = np.stack(images)
        results.append(entry)
        if done or not expert:
            break
    return results


def collect():
    jobs = [(BASE, seed, list(np.random.default_rng(seed).permutation(KINDS)), True)
            for seed in range(101, 113)]
    return [r for batch in run_many(drill, jobs, 6) for r in batch]

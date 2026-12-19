"""Paired expert and model drives for speed and traffic control experiments."""
import hashlib

import numpy as np

from src.sim.rules import BEFORE, OVER, STOPPED
from . import pid_plan
from .perception_roads import conditions
from .pid_driver import LaneDriver
from .pid_trial import Oracle, world
from .practice import valid_reference
from .sim import Views, _drive, run_many


def cases(count, validation):
    for index in range(count + validation):
        for template, start in (("country", 61000), ("town", 62000)):
            yield (template, start + index if index < count else start + 500 + index - count)


def scene(template, seed):
    return world(seed, template, conditions(seed) if template == "country" else {})


def traffic(planner, now):
    """Teacher-only label for the nearest known control and its stopping station."""
    station = planner._last_projection[0]
    for p in planner.stops:
        distance = p.s - station
        if p.known and not p.cleared and -1 <= distance <= 80 and p.kind in ("stop_sign", "signal"):
            kind = "sign" if p.kind == "stop_sign" else p.shows(now)
            return ("none", "sign", "red", "yellow", "green").index(kind), max(0., distance)
    return 0, 80.


def capture(template, seed, raw):
    from src.sim.device import Device

    env = scene(template, seed)
    origin = float(env._planner._last_projection[0])
    views = Views(Device(env))
    frames = []

    class Teacher(Oracle):
        def step(self, telemetry, manual):
            if env.time + 1e-9 >= self.next_capture:
                frames.append((*views(), pid_plan.sensors(telemetry.state), pid_plan.label(telemetry),
                               traffic(env._planner, env.time)))
            return super().step(telemetry, manual)

    env.attach_controller(Teacher())
    env._controller.enable()
    result = _drive(env, 60 if template == "town" else 40, lambda: None)
    result.update(origin=origin, seed=seed, template=template, accepted=valid_reference(result) and not result["crash"],
                  geometry=hashlib.sha256(env.world.route.points.tobytes()).hexdigest())
    if result["accepted"]:
        names = ("road", "wide", "state", "label", "control")
        np.savez(raw / f"{seed}.npz", **dict(zip(names, map(np.stack, zip(*frames)))))
    print(seed, result["metres"], result["signs_passed"], result["violations"], flush=True)
    return result


def evaluate(template, seed, checkpoint, expert_speed=False):
    """Score the exported driver, optionally isolating steering with expert speed."""
    env = scene(template, seed)
    origin = float(env._planner._last_projection[0])
    if expert_speed:
        from .one_road import Assisted
        driver = Assisted(checkpoint, "learned-steering")
    else:
        driver = LaneDriver(checkpoint)
    env.attach_controller(driver)
    driver.enable()
    trace = []

    def observe():
        trace.append((env.time, env._planner._last_projection[0], abs(env._telemetry.state.v_ego)))

    report = _drive(env, 60 if template == "town" else 40, observe)
    report.update(origin=origin, seed=seed, template=template,
                  geometry=hashlib.sha256(env.world.route.points.tobytes()).hexdigest())
    times, stations, speeds = np.array(trace).T
    events = []
    for point in env._planner.stops:
        if point.kind not in ("signal", "stop_sign") or point.s > stations.max() + BEFORE:
            continue
        near = (stations >= point.s - BEFORE) & (stations <= point.s + OVER)
        stopped = near & (speeds <= STOPPED)
        crossed = stations.max() >= point.s + OVER
        red = np.array([point.state_fn(t) == "red" for t in times]) if point.state_fn else np.zeros_like(near)
        events.append(dict(kind=point.kind, line=round(point.s, 1), crossed=bool(crossed),
                           red_stop=bool((stopped & red).any()), stopped=bool(stopped.any()),
                           first_stop_m=round(float(point.s - stations[stopped][0]), 2) if stopped.any() else None,
                           hold_s=round(env.dt * int(stopped.sum()), 2)))
    report["events"] = events
    print(checkpoint.stem, seed, report["metres"], report["violations"], events, flush=True)
    return report


def drive(checkpoint, jobs, workers, expert_speed=False):
    return run_many(evaluate, [(*job, checkpoint, expert_speed) for job in jobs], workers)


def score(reports, references):
    """Give no credit for avoiding a violation by never reaching the junction."""
    if len(reports) != len(references):
        raise ValueError("Missing drive")
    for r, expert in zip(reports, references, strict=True):
        same = all(r[k] == expert[k] for k in ("geometry", "seed", "template"))
        if (not expert["accepted"] or not same or abs(r["origin"] - expert["origin"]) > .01
                or expert["metres"] <= expert["origin"]):
            raise ValueError("Expected a valid expert drive on the same road")
        progress = (r["metres"] - r["origin"]) / (expert["metres"] - expert["origin"])
        r["progress"] = round(progress, 3)
        stranded = any(e["stopped"] and not e["crossed"] and e["kind"] == "stop_sign" for e in r["events"])
        r["passed"] = (valid_reference(r) and not r["crash"] and .8 <= progress <= 1.2
                       and not stranded and r["stationary_end_s"] < 4)
    result = {}
    for template in ("country", "town"):
        group = [r for r in reports if r["template"] == template]
        events = [e for r in group for e in r["events"]]
        signs = [e for e in events if e["kind"] == "stop_sign"]
        violations = [v for r in group for v in r["violations"]]
        result[template] = dict(drives=len(group), passed=sum(r["passed"] for r in group),
                                crashes=sum(bool(r["crash"]) for r in group),
                                signs_reached=len(signs), signs_stopped=sum(e["stopped"] for e in signs),
                                signs_resumed=sum(e["stopped"] and e["crossed"] for e in signs),
                                missed_signs=violations.count("stop_sign"), ran_red=violations.count("red_light"),
                                red_stops=sum(e["red_stop"] for e in events))
    return result

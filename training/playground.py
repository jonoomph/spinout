"""A seeded, continuous lesson. Only completed PID recoveries supply labels."""

import math
import random

import numpy as np

from .sim import FPS, _drive, model_controller, open_env


def disturb(command, action):
    from src.sim.control_api import DriverCommand

    if action == "accelerate":
        return DriverCommand(command.steer, .65, 0.)
    if action == "brake":
        return DriverCommand(command.steer, 0., .35)
    bias = {"left": .08, "right": -.08}[action]
    return DriverCommand(max(-1., min(1., command.steer + bias)), command.throttle, command.brake)


class Lesson:
    """Decide who drives at each control tick, independently of rendering or worker order."""

    def __init__(self, seed, disturbances):
        self.rng = random.Random(seed)
        self.disturbances = disturbances
        self.next_action = self.rng.randint(25, 45)
        self.events = []
        self.action = self.recovery = None
        self.stable = self.stopped = 0

    def update(self, tick, speed, offset, heading, stop_distance=math.inf):
        aligned = offset < .4 and heading < .08
        # Allow one second of approach plus braking at 2 m/s².
        approaching_stop = stop_distance <= 2 + speed + speed ** 2 / 4
        if self.recovery is not None:
            self.stable = self.stable + 1 if aligned else 0
            if not approaching_stop and self.stable >= FPS and tick - self.recovery >= 2 * FPS:
                self.events[-1]["handback"] = tick
                self.recovery = None
                self.stopped = 0
                self.next_action = tick + self.rng.randint(20, 40)
            return

        self.stopped = self.stopped + 1 if speed < .25 else 0
        reason = None
        if approaching_stop:
            reason = "planned stop"
        elif offset > .85 or heading > .20:
            reason = "drift"
        elif self.stopped >= 5 * FPS:
            reason = "standstill"
        elif self.action and tick >= self.end_action:
            if self.rng.getrandbits(1):
                reason = "forced practice"
            self.next_action = tick + self.rng.randint(25, 45)
        elif self.disturbances and not self.action and tick >= self.next_action and aligned and speed > 2:
            self.action = self.rng.choice(("accelerate", "brake", "left", "right"))
            duration = self.rng.randint(10, 20) if self.action in ("accelerate", "brake") else self.rng.randint(4, 9)
            self.end_action = tick + duration
            self.events.append(dict(tick=tick, action=self.action, duration=duration))

        if self.action and (reason or tick >= self.end_action):
            self.events[-1]["duration"] = tick - self.events[-1]["tick"]
            self.action = None
        if reason:
            self.stable = 0
            self.recovery = tick
            self.events.append(dict(tick=tick, takeover=reason))


def lesson_drive(path, scene, seconds, seed, disturbances, guard_stops=False):
    env = open_env(*scene)
    lesson = Lesson(seed, disturbances)
    features, labels = [], []

    def step(driver, telemetry, manual):
        tick = len(features)
        plan = telemetry.target
        lesson.update(tick, abs(telemetry.state.v_ego), abs(plan.road_lateral_error),
                      abs(plan.road_heading_error), plan.stop_distance if guard_stops else math.inf)
        if lesson.recovery == tick:
            driver.take_over(math.inf)
            telemetry = env._telemetry
        elif driver.expert and lesson.recovery is None:
            driver.hand_back()

        target = driver.unlabeled()
        if driver.expert:
            command, target = driver.expert_sample(telemetry, manual)
        else:
            command = driver.command(telemetry, manual)
            if lesson.action:
                command = disturb(command, lesson.action)
        features.append(driver.features)
        labels.append(target)
        return command

    driver = model_controller(str(path), lesson=step)
    driver.attach(env)
    env.attach_controller(driver)
    driver.enable()
    report = _drive(env, seconds, lambda: None)
    y = completed_labels(labels, lesson.events, report)
    report.update(lesson_seed=seed, events=lesson.events, supervised_ticks=int(np.isfinite(y[:, :3]).all(1).sum()))
    return dict(report=report, x=np.stack(features), y=y)


def completed_labels(labels, events, report):
    """Fail closed on unsafe drives and discard any unfinished takeover."""
    y = np.full((len(labels), len(labels[0])), np.nan, dtype=np.float32)
    if report["violations"] or report["crash"] or report["ended"] not in ("time", "route_end"):
        return y
    for event in events:
        if "handback" in event:
            span = slice(event["tick"], event["handback"])
            values = np.asarray(labels[span], dtype=np.float32)
            if np.isfinite(values[:, :3]).all():
                y[span] = values
    return y

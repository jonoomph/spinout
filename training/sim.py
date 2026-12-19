"""The simulator as training sees it: drives made on demand, and a model at the wheel.

Nothing is saved to disk: a drive is its seed, and it is made again when it is wanted.

    moments = expert_drive(seed=3, seconds=40)      # the expert drives; pictures, inputs, labels
    result = model_drive("model.onnx", seed=3, seconds=40)

Each runs in a process of its own (see :func:`run_many`), which owns one OpenGL context.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Optional

import numpy as np

# A reproduction and all its spawned simulators share a private output directory.
RUNS = Path(os.environ.get("SPINOUT_RUNS", "training/runs"))
FPS = 10.0                          # moments a second
SIZE = (512, 192)                   # width, height of each picture the model sees
ROAD_FOCAL = 910.0                  # px: the long-range camera, as openpilot's model sees it
ROAD_HORIZON = 48                   # rows down from the top: the rest of the picture is road
WIDE_FOV = 120.0                    # degrees, flat (a fisheye comes later)
#: Empty roads, at noon, in the dry: only the road to learn.
EMPTY = {"traffic": None, "parked": "none", "animals": "none", "debris": "none",
         "weather": "dry", "precipitation": "none", "sun_time_hours": 12.0}
SCALARS = ("speed", "speed_limit", "intent_distance", "blind_left", "blind_right") + tuple(f"intent_{k}" for k in range(7))


# -- one sim per process -------------------------------------------------------


def _gl() -> None:
    """A hidden window for the renderer to belong to, on the graphics card (as ``tools.record_drive``)."""
    os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame

    if not pygame.display.get_init() or pygame.display.get_surface() is None:
        pygame.init()
        pygame.display.set_mode((320, 200), pygame.OPENGL | pygame.DOUBLEBUF)


def open_env(seed: int, world: Optional[str] = None, cfg: Optional[dict] = None):
    """A world for ``seed``, with its renderer, not held to the clock and drawing no window."""
    _gl()
    from src.game import DEFAULT_GAME_ENV_CFG
    from src.sim.environment import Environment

    config = {**DEFAULT_GAME_ENV_CFG, **EMPTY, **(cfg or {}), "seed": seed, "realtime": False}
    if world:
        config["world"] = world
    env = Environment(config, mode="eval")
    env.reset(seed=seed)
    env.init_renderer()
    env.skip_render = True
    renderer = env.render_ctx.ctx.info["GL_RENDERER"]
    if "llvmpipe" in renderer.lower():
        raise RuntimeError(f"drawing in software ({renderer}): far too slow to train with")
    return env


class Views:
    """Two 512×192 RGB views. With full_road the narrow camera retains all 288 rows."""

    def __init__(self, device, *, full_road=False) -> None:
        from src.sim.device import CameraSpec

        self.full_road = full_road

        width, height = SIZE
        self.device = device
        # The long-range picture is cut from a taller one, centred on the horizon, as openpilot
        # cuts its own: only the top ``ROAD_HORIZON`` rows are above it.
        self.tall = 2 * (height - ROAD_HORIZON)
        self.road = CameraSpec(width, self.tall, math.degrees(2.0 * math.atan(0.5 * width / ROAD_FOCAL)))
        self.wide = CameraSpec(width, height, WIDE_FOV)

    def __call__(self):
        height = SIZE[1]
        road = self.device.image(self.road)
        if not self.full_road:
            road = road[self.tall - height:]
        return np.ascontiguousarray(road), self.device.image(self.wide)


def scalars(frame, with_feedback: bool = False) -> np.ndarray:
    """The model's other inputs, each about -1 to 1: see :data:`SCALARS`."""
    limit = frame.speed_limit if math.isfinite(frame.speed_limit) else 0.0
    to_go = frame.intent_distance
    to_go = min(to_go, 200.0) / 200.0 if math.isfinite(to_go) else 1.0
    return np.concatenate((
        [frame.speed / 30.0, limit / 30.0, to_go, float(frame.blindspot[0]), float(frame.blindspot[1])],
        np.asarray(frame.intent, dtype=float),
        [frame.steering_angle_deg / 90.0, frame.gyroscope[2] * 3.0] if with_feedback else [],
    )).astype(np.float32)


def lateral_accel(curvature: float, speed: float) -> float:
    """Steering as the model gives it [m/s^2]: curvature scaled so it means the same at any speed."""
    return curvature * max(2.5, speed) ** 2


def curvature_of(lat: float, speed: float) -> float:
    return lat / max(2.5, speed) ** 2


def turn_report(maneuvers, stops, trace):
    """Check progress through each mapped turn using the route projection at each physics tick."""
    if not trace:
        return []
    seconds, station, offset, speed = np.asarray(trace).T
    results = []
    for move in maneuvers:
        if move["kind"] not in ("left", "right"):
            continue
        start, end = move["s"], move["end_s"]
        if end < station[0] or start > station.max() + 30:
            continue
        # A town stop line is typically 4–6 m before the turn begins.
        stop = max((p for p in stops if p.kind in ("signal", "stop_sign") and 0 <= start - p.s <= 12),
                   key=lambda p: p.s, default=None)
        line = start if stop is None else stop.s
        near = (station >= line - 8) & (station <= line + 2)
        entered = np.flatnonzero(station >= line - 8)
        exited = np.flatnonzero(station >= end + 3)
        worst = None
        if entered.size:
            section = slice(entered[0], exited[0] + 1 if exited.size else None)
            worst = round(float(offset[section].max()), 3)
        results.append({
            "direction": move["kind"], "start_m": round(float(start), 1),
            "control": stop.kind if stop else None,
            "red_on_approach": bool(stop and stop.state_fn and
                                    any(stop.state_fn(float(t)) == "red" for t in seconds[near])),
            "min_speed_mps": round(float(speed[near].min()), 2) if near.any() else None,
            "reached_exit": bool(exited.size), "worst_off": worst,
        })
    return results


def _drive(env, until: float, on_moment: Callable, *, history=None) -> dict:
    """Step ``env`` to ``until``, calling ``on_moment`` ``FPS`` times a second; how the drive went."""
    planner = env._planner
    trace = list(history or [])
    off, worst, n, last_s = 0.0, 0.0, 0, 0.0
    ended = "time"
    stationary = longest_stop = 0.0
    throttle_ticks = brake_ticks = 0
    while env.time < until - 1e-9:
        _, _, terminated, truncated, info = env.step(None, [])
        # The first command runs on step one. Sampling at multiples of
        # 0.1 s catches the held command just before its replacement.
        if env._controller_following_last_step and env._controller_timer == 0.0:
            command = env._controller_last_command
            throttle_ticks += int(command.throttle > 0.02)
            brake_ticks += int(command.brake > 0.02)
            on_moment()
        stationary = stationary + env.dt if abs(env._telemetry.state.v_ego) < 0.25 else 0.0
        longest_stop = max(longest_stop, stationary)
        where = planner._last_projection
        if where is not None:
            off += abs(float(where[1]))
            worst = max(worst, abs(float(where[1])))
            n += 1
            last_s = float(where[0])
            trace.append((env.time, last_s, abs(float(where[1])), abs(env._telemetry.state.v_ego)))
        if terminated or truncated:
            ended = info.get("reason") or "over"
            break
    crash = getattr(env, "crash", None)
    stops = getattr(planner.speed, "stops", None) or []
    turns = turn_report(env.world.route.maneuvers, planner.stops, trace)
    return {"turns": turns, "ended": ended, "seconds": round(float(env.time), 2), "metres": round(last_s, 1),
            "mean_off": round(off / max(n, 1), 3), "worst_off": round(worst, 3),
            "crash": None if not crash else {"kind": crash["kind"], "fault": crash["fault"]},
            "stationary_end_s": round(stationary, 2), "longest_stationary_s": round(longest_stop, 2),
            "throttle_ticks": throttle_ticks, "brake_ticks": brake_ticks,
            "signs_passed": sum(1 for stop in stops if stop.kind == "stop_sign" and stop.cleared),
            "violations": [v["kind"] for v in env.violations], "cost": round(float(env.episode_cost), 1)}


# -- the expert drives ---------------------------------------------------------


def expert_drive(seed: int, seconds: float = 40.0, world: Optional[str] = None, place_every: float = 0.0,
                 with_feedback: bool = False) -> dict:
    """The built-in driver drives ``seed`` for ``seconds``: every moment's pictures, inputs and labels.

    ``steer`` is the lateral acceleration its steering asks for [m/s^2], ``accel`` the
    acceleration it wants [m/s^2], ``stop`` whether it is holding the car still.

    ``place_every`` [s]: put the car off its line that often (``src.sim.place``), where it can
    get back from, so the drive shows what to do there; the expert brings it back.
    """
    from src.sim.place import put, random_spot

    from src.controllers.pid import PIDDriveController
    from src.sim.device import Device

    env = open_env(seed, world)
    controller = PIDDriveController()
    controller.attach(env)
    env.attach_controller(controller)
    controller.enable()
    device = Device(env)
    views = Views(device)
    rows = {k: [] for k in ("road", "wide", "scalars", "steer", "accel", "stop")}
    rng = np.random.default_rng([seed, 7])
    placing = {"next": place_every, "done": 0, "refused": 0}

    def moment():
        frame = device.read(images=False, labels=False)
        road, wide = views()
        rows["road"].append(road)
        rows["wide"].append(wide)
        rows["scalars"].append(scalars(frame, with_feedback))
        rows["steer"].append(lateral_accel(frame.expert_curvature, frame.speed))
        rows["accel"].append(frame.expert_accel)
        rows["stop"].append(frame.expert_should_stop)
        if place_every and env.time >= placing["next"]:
            placing["next"] = env.time + place_every
            spot = random_spot(env, rng, left=2.0, turn=10.0)
            if spot is None:
                placing["refused"] += 1
            else:
                put(env, spot)
                placing["done"] += 1

    report = _drive(env, seconds, moment)
    out = {k: np.stack(v) for k, v in rows.items()}
    out["steer"], out["accel"] = out["steer"].astype(np.float32), out["accel"].astype(np.float32)
    out["report"] = {**report, "seed": seed, "world": env.world.network.template,
                     "placed": placing["done"], "not_placed": placing["refused"]}
    return out


# -- the model drives ----------------------------------------------------------


def model_controller(onnx_path: str, mode: str = "full", *, lesson=None, interactive=False, tracking="direct"):
    """A controller that runs an ONNX file ``FPS`` times a second and turns its answer into
    steering and pedals.  (The simulator's modules are imported here, in the sim's process.)

    ``mode``: "full", "steer" (the expert works the pedals) or "pedals" (the expert steers).
    In any mode, :meth:`take_over` hands the car to the expert for a while (see
    :func:`model_drive`); its commands are then labels, as on its own drives."""
    from concurrent.futures import ThreadPoolExecutor

    import onnxruntime as ort

    from src.controllers.longitudinal import PedalModel
    from src.controllers.pid import PIDDriveController
    from src.sim.control_api import DriverCommand
    from src.sim.device import Device

    class Driver(PIDDriveController):
        expert = False

        def __init__(self) -> None:
            super().__init__(control_rate_hz=FPS)
            self.name = "model"
            options = ort.SessionOptions()
            if interactive and (lesson is not None or mode != "full"):
                raise ValueError("Interactive inference requires standalone model control")
            self.worker = None
            self.pending = None
            if interactive:
                # Poll at display cadence, keeping the planner preview at 10 Hz.
                self.control_rate_hz = 60.
                options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            options.intra_op_num_threads = 6 if interactive else 2
            self.session = ort.InferenceSession(onnx_path, options, providers=["CPUExecutionProvider"])
            inputs = {i.name: i.shape for i in self.session.get_inputs()}
            self.planning = any(o.name == "plan" for o in self.session.get_outputs())
            if tracking != "direct" and (not self.planning or mode != "full" or tracking not in ("path", "both")):
                raise ValueError("Path tracking needs a planning checkpoint in full control mode")
            self.preview = None
            if self.planning and interactive:
                from .preview import Preview
                self.preview = Preview()
            self.with_feedback = inputs["scalars"][1] == len(SCALARS) + 2
            self.memory = np.zeros((1, inputs["memory"][1]), np.float32) if "memory" in inputs else None
            self.device = self.views = self._pedals = None
            self._trim = 0.0
            self._prev_v: Optional[float] = None
            self._accel = 0.0
            self.last: dict = {}
            self.expert = False             # its commands are labels only while it has the car
            self.expert_until = -1.0

        @property
        def controls_speed(self) -> bool:
            # Hold the speed plan while PID follows it. Rebuilding the plan
            # from current speed each tick starves the expert of acceleration.
            return self.expert or mode == "steer"

        def take_over(self, seconds: float) -> None:
            """The expert drives for ``seconds`` from here, starting afresh (``place.put`` without moving
            the car): its steering and pedals reset, and the planner lays a way back to the line."""
            env, planner = self._env, self._env._planner
            body = env.car.body
            forward = body.rot.rotate(np.array([0.0, 0.0, 1.0]))
            speed = float(np.hypot(body.vel[0], body.vel[2]))
            truth = getattr(self.leads, "truth", None)
            seen = (truth._past, truth._env) if truth is not None else None
            PIDDriveController.reset(self)
            if seen is not None:
                truth._past, truth._env = seen
            env._controller_last_command = None
            env._controller_timer = 0.0
            planner._last_projection = None
            planner.plan_merge(body.pos, math.atan2(forward[0], forward[2]), speed, 0.0)
            plan = planner.speed
            plan.profile = type(plan.profile)(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0))
            env._refresh_initial_telemetry()
            self.expert, self.expert_until = True, float(env.time) + seconds

        def reset(self):
            super().reset()
            self.hand_back()
            if self.pending is not None:
                self.pending.cancel()
                self.pending = None
            if self.preview is not None:
                self.preview.clear()
            self.held = DriverCommand()
            self.next_capture = 0.
            self._pedals = None
            self.last = {}
            if self.memory is not None:
                self.memory = np.zeros_like(self.memory)

        def on_attach(self) -> None:
            self.device = Device(self._env)
            self.views = Views(self.device)

        def on_detach(self):
            if self.worker is not None:
                self.worker.shutdown(wait=False, cancel_futures=True)
                self.worker = None

        def unlabeled(self):
            from .plan import SIZE as plan_size
            return np.full(3 + (plan_size if self.planning else 0), np.nan, dtype=np.float32)

        def expert_sample(self, telemetry, manual, *, pixels=False):
            """Watch one PID tick and label the pre-action frame with its request."""
            if not self.expert or self._env.time >= self.expert_until:
                raise RuntimeError("Cannot label a model command as expert supervision")
            if pixels:
                # Expert-only collection. Encode the images on the learner GPU.
                frame, inputs = self.capture()
                self.features = inputs["scalars"][0]
                self.pixels = np.stack((inputs["road"][0], inputs["wide"][0]))
            else:
                frame, _ = self.predict()
            command = super().step(telemetry, manual)
            target = (lateral_accel(self.device.curvature_of(command.steer), frame.speed),
                      self.speed.last_request, self.speed.standing)
            if self.planning:
                from .plan import targets
                target = np.concatenate((target, targets(self.device).ravel()))
            if pixels:
                from .plan import road_state
                target = np.concatenate((target, road_state(self._env._planner, telemetry.target)))
            return command, target

        def hand_back(self):
            """Keep recurrent history when the model watched the expert drive."""
            self.expert = False
            self._trim, self._prev_v, self._accel = 0.0, None, 0.0

        def step(self, telemetry, manual):
            if interactive:
                return self.live_command(telemetry, manual)
            if lesson is not None:
                return lesson(self, telemetry, manual)
            return self.command(telemetry, manual)

        def live_command(self, telemetry, manual):
            # Only ONNX runs off-thread. OpenGL and controller state stay on
            # the game thread. Never queue stale frames behind a slow inference.
            if self.pending is not None and self.pending.done():
                outputs = self.pending.result()
                out = self.unpack(outputs)
                if self.preview is not None:
                    self.preview.update(self.captured_frame, outputs[3][0], self.reference)
                self.pending = None
                self.held = self.controls(self.captured_frame, out, self.captured_telemetry, manual)
            if self.pending is None and self._env.time + 1e-9 >= self.next_capture:
                if self.worker is None:
                    self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy")
                self.captured_frame, inputs = self.capture()
                self.captured_telemetry = telemetry
                self.pending = self.worker.submit(self.session.run, None, inputs)
                if self.preview is not None:
                    self.reference = self.device.future_path()[0]
                self.next_capture = self._env.time + 1 / FPS
            return self.held

        def command(self, telemetry, manual):
            if self.expert:
                if self._env.time < self.expert_until:
                    return super().step(telemetry, manual)
                self.expert = False
                if self.memory is not None:
                    self.memory = np.zeros_like(self.memory)
                self._trim, self._prev_v = 0.0, None
            frame, out = self.predict()
            return self.controls(frame, out, telemetry, manual)

        def controls(self, frame, out, telemetry, manual):
            steer_lat, accel, stop = float(out[0]), float(out[2]), float(out[4]) > 0.0
            if tracking != "direct":
                from .plan import track
                steer_lat, accel, stop = track(self.future, frame.speed, steer_lat, accel, stop,
                                               pedals=tracking == "both")
            self.last = {"steer": steer_lat, "accel": accel, "stop": stop}
            wheel = -math.atan(float(self._env.car.wheelbase_m) * curvature_of(steer_lat, frame.speed))
            steer = self.device.command(0.0, math.degrees(wheel) * self.device.config.steer_ratio).steer
            throttle, brake = self._pedal(accel, stop, telemetry)
            if mode != "full":
                expert = super().step(telemetry, manual)
                self.last["expert_steer"] = expert.steer
                self.last["model_steer"] = steer
                if mode == "steer":
                    throttle, brake = expert.throttle, expert.brake
                else:
                    steer = expert.steer
            return DriverCommand(steer=steer, throttle=throttle, brake=brake)

        def predict(self):
            frame, inputs = self.capture()
            return frame, self.unpack(self.session.run(None, inputs))

        def capture(self):
            frame = self.device.read(images=False, labels=False)
            road, wide = self.views()
            values = scalars(frame, self.with_feedback)
            inputs = {"road": road[None], "wide": wide[None], "scalars": values[None]}
            if self.memory is not None:
                inputs["memory"] = self.memory
            return frame, inputs

        def unpack(self, outputs):
            if self.planning:
                self.future = outputs[3][0]
            if self.memory is not None:
                self.memory = outputs[1]
            self.features = outputs[2][0] if len(outputs) > 2 else None
            return outputs[0][0]

        def _pedal(self, accel: float, stop: bool, telemetry) -> tuple:
            """As the openpilot bridge works the pedals: a model of them, trimmed by what the car does.

            What the car does is measured from its speed between one moment and the next, and
            smoothed, as the expert's own speed controller does: the acceleration in the telemetry
            is over one physics step, and a car standing still read 2.35 m/s^2 by it, which wound
            the trim down until the pedal did nothing.
            """
            state, v = telemetry.state, telemetry.state.v_ego
            if self._prev_v is not None:
                self._accel += 0.5 * ((v - self._prev_v) * FPS - self._accel)
            self._prev_v = v
            if stop:
                self._trim = 0.0
                return 0.0, 0.3
            if self._pedals is None:
                self._pedals = PedalModel.from_car(self._env.car)
            self._trim = float(np.clip(self._trim + 2.0 * (accel - self._accel) / FPS, -2.0, 2.0))
            need = accel + self._trim + self._pedals.resistance(v) + 9.81 * math.sin(state.pitch)
            if need >= 0.0:
                return float(np.clip(need / self._pedals.accel_at_full_throttle(v), 0.0, 1.0)), 0.0
            return 0.0, float(np.clip(-need / self._pedals.brake_decel, 0.0, 1.0))

    return Driver()


def model_drive(onnx_path: str, seed: int, seconds: float = 40.0, world: Optional[str] = None,
                mode: str = "full", takeover: Optional[tuple] = None,
                stalled_seconds: float = 0.0) -> dict:
    """The model drives ``seed``; how it went.

    ``takeover`` ``(metres off, degrees off, seconds)``: when the car is that far off its line,
    or turned that far from it, the expert takes over for that long and then hands back.  The
    moments it drives are kept, pictures and labels, as ``expert_drive`` keeps them: they start
    where the model went wrong, which is what the model needs to learn from (DAgger).
    With a positive stalled_seconds, also ask the expert to check prolonged standstills.
    """
    from src.sim.device import Device

    env = open_env(seed, world)
    driver = model_controller(onnx_path, mode)
    driver.attach(env)
    env.attach_controller(driver)
    driver.enable()
    device, views = Device(env), Views(Device(env))
    rows = {k: [] for k in ("road", "wide", "scalars", "steer", "accel", "stop")}
    count = {"takeovers": 0, "model_metres": 0.0}
    last = {"s": None, "moving": 0.0}

    def moment():
        where = env._planner._last_projection
        if where is not None and not driver.expert and last["s"] is not None:
            count["model_metres"] += max(float(where[0]) - last["s"], 0.0)
        last["s"] = None if where is None else float(where[0])
        if driver.expert or abs(env._telemetry.state.v_ego) >= 0.25:
            last["moving"] = env.time
        if driver.expert:
            frame = device.read(images=False, labels=False)
            road, wide = views()
            rows["road"].append(road)
            rows["wide"].append(wide)
            rows["scalars"].append(scalars(frame, driver.with_feedback))
            rows["steer"].append(lateral_accel(frame.expert_curvature, frame.speed))
            rows["accel"].append(frame.expert_accel)
            rows["stop"].append(frame.expert_should_stop)
        elif takeover is not None and where is not None:
            forward = env.car.body.rot.rotate(np.array([0.0, 0.0, 1.0]))
            turned = math.degrees((math.atan2(forward[0], forward[2]) - float(where[2]) + math.pi) % (2 * math.pi) - math.pi)
            stalled = stalled_seconds > 0 and env.time - last["moving"] >= stalled_seconds
            if stalled or abs(float(where[1])) > takeover[0] or abs(turned) > takeover[1]:
                driver.take_over(takeover[2])
                count["takeovers"] += 1

    report = {**_drive(env, seconds, moment), "seed": seed, "world": env.world.network.template,
              "takeovers": count["takeovers"], "model_metres": round(count["model_metres"], 1)}
    if takeover is None:
        return report
    out = {k: (np.stack(v) if v else None) for k, v in rows.items()}
    if out["steer"] is not None:
        out["steer"], out["accel"] = out["steer"].astype(np.float32), out["accel"].astype(np.float32)
    out["report"] = report
    return out


def expert_report(seed: int, seconds: float = 40.0, world: Optional[str] = None, cfg: Optional[dict] = None) -> dict:
    """How the built-in driver does on ``seed``, with no pictures taken (for comparison)."""
    from src.controllers.pid import PIDDriveController

    env = open_env(seed, world, cfg)
    controller = PIDDriveController()
    controller.attach(env)
    env.attach_controller(controller)
    controller.enable()
    return {**_drive(env, seconds, lambda: None), "seed": seed, "world": env.world.network.template}


# -- many at once --------------------------------------------------------------


def _one_thread() -> None:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"


def run_many(fn: Callable, jobs: list, workers: int = 10) -> list:
    """``fn(*job)`` for every job, each in a fresh process (``spawn``): results in the same order."""
    import multiprocessing as mp

    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=mp.get_context("spawn"),
                             initializer=_one_thread, max_tasks_per_child=1) as pool:
        futures = [pool.submit(fn, *job) for job in jobs]
        return [future.result() for future in futures]

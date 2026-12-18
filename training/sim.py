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
from typing import Callable, Optional

import numpy as np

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
    """The two pictures the model sees, ``(192, 512, 3)`` uint8 RGB each."""

    def __init__(self, device) -> None:
        from src.sim.device import CameraSpec

        width, height = SIZE
        self.device = device
        # The long-range picture is cut from a taller one, centred on the horizon, as openpilot
        # cuts its own: only the top ``ROAD_HORIZON`` rows are above it.
        self.tall = 2 * (height - ROAD_HORIZON)
        self.road = CameraSpec(width, self.tall, math.degrees(2.0 * math.atan(0.5 * width / ROAD_FOCAL)))
        self.wide = CameraSpec(width, height, WIDE_FOV)

    def __call__(self):
        height = SIZE[1]
        road = self.device.image(self.road)[self.tall - height:]
        return np.ascontiguousarray(road), self.device.image(self.wide)


def scalars(frame) -> np.ndarray:
    """The model's other inputs, each about -1 to 1: see :data:`SCALARS`."""
    limit = frame.speed_limit if math.isfinite(frame.speed_limit) else 0.0
    to_go = frame.intent_distance
    to_go = min(to_go, 200.0) / 200.0 if math.isfinite(to_go) else 1.0
    return np.concatenate((
        [frame.speed / 30.0, limit / 30.0, to_go, float(frame.blindspot[0]), float(frame.blindspot[1])],
        np.asarray(frame.intent, dtype=float),
    )).astype(np.float32)


def lateral_accel(curvature: float, speed: float) -> float:
    """Steering as the model gives it [m/s^2]: curvature scaled so it means the same at any speed."""
    return curvature * max(2.5, speed) ** 2


def curvature_of(lat: float, speed: float) -> float:
    return lat / max(2.5, speed) ** 2


def _drive(env, until: float, on_moment: Callable) -> dict:
    """Step ``env`` to ``until``, calling ``on_moment`` ``FPS`` times a second; how the drive went."""
    planner = env._planner
    off, worst, n, last_s, moments = 0.0, 0.0, 0, 0.0, 0
    ended = "time"
    while env.time < until - 1e-9:
        _, _, terminated, truncated, info = env.step(None, [])
        if env.time + 1e-9 >= moments / FPS:
            on_moment()
            moments += 1
        where = planner._last_projection
        if where is not None:
            off += abs(float(where[1]))
            worst = max(worst, abs(float(where[1])))
            n += 1
            last_s = float(where[0])
        if terminated or truncated:
            ended = info.get("reason") or "over"
            break
    crash = getattr(env, "crash", None)
    return {"ended": ended, "seconds": round(float(env.time), 2), "metres": round(last_s, 1),
            "mean_off": round(off / max(n, 1), 3), "worst_off": round(worst, 3),
            "crash": None if not crash else {"kind": crash["kind"], "fault": crash["fault"]},
            "cost": round(float(env.episode_cost), 1)}


# -- the expert drives ---------------------------------------------------------


def expert_drive(seed: int, seconds: float = 40.0, world: Optional[str] = None, place_every: float = 0.0) -> dict:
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
        rows["scalars"].append(scalars(frame))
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


def model_controller(onnx_path: str, mode: str = "full"):
    """A controller that runs an ONNX file ``FPS`` times a second and turns its answer into
    steering and pedals.  (The simulator's modules are imported here, in the sim's process.)

    ``mode``: "full", "steer" (the expert works the pedals) or "pedals" (the expert steers).
    In any mode, :meth:`take_over` hands the car to the expert for a while (see
    :func:`model_drive`); its commands are then labels, as on its own drives."""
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
            self.controls_speed = mode != "full"     # (the expert's pedals follow the sim's speed plan)
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            self.session = ort.InferenceSession(onnx_path, options, providers=["CPUExecutionProvider"])
            self.device = self.views = self._pedals = None
            self._trim = 0.0
            self._prev_v: Optional[float] = None
            self._accel = 0.0
            self.last: dict = {}
            self.expert = False             # its commands are labels only while it has the car
            self.expert_until = -1.0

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

        def on_attach(self) -> None:
            self.device = Device(self._env)
            self.views = Views(self.device)

        def step(self, telemetry, manual):
            if self.expert:
                if self._env.time < self.expert_until:
                    return super().step(telemetry, manual)
                self.expert = False
                self._trim, self._prev_v = 0.0, None
            frame = self.device.read(images=False, labels=False)
            road, wide = self.views()
            out = self.session.run(None, {"road": road[None], "wide": wide[None], "scalars": scalars(frame)[None]})[0][0]
            steer_lat, accel, stop = float(out[0]), float(out[2]), float(out[4]) > 0.0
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
                mode: str = "full", takeover: Optional[tuple] = None) -> dict:
    """The model drives ``seed``; how it went.

    ``takeover`` ``(metres off, degrees off, seconds)``: when the car is that far off its line,
    or turned that far from it, the expert takes over for that long and then hands back.  The
    moments it drives are kept, pictures and labels, as ``expert_drive`` keeps them: they start
    where the model went wrong, which is what the model needs to learn from (DAgger).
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
    last = {"s": None}

    def moment():
        where = env._planner._last_projection
        if where is not None and not driver.expert and last["s"] is not None:
            count["model_metres"] += max(float(where[0]) - last["s"], 0.0)
        last["s"] = None if where is None else float(where[0])
        if driver.expert:
            frame = device.read(images=False, labels=False)
            road, wide = views()
            rows["road"].append(road)
            rows["wide"].append(wide)
            rows["scalars"].append(scalars(frame))
            rows["steer"].append(lateral_accel(frame.expert_curvature, frame.speed))
            rows["accel"].append(frame.expert_accel)
            rows["stop"].append(frame.expert_should_stop)
        elif takeover is not None and where is not None:
            forward = env.car.body.rot.rotate(np.array([0.0, 0.0, 1.0]))
            turned = math.degrees((math.atan2(forward[0], forward[2]) - float(where[2]) + math.pi) % (2 * math.pi) - math.pi)
            if abs(float(where[1])) > takeover[0] or abs(turned) > takeover[1]:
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


def expert_report(seed: int, seconds: float = 40.0, world: Optional[str] = None) -> dict:
    """How the built-in driver does on ``seed``, with no pictures taken (for comparison)."""
    from src.controllers.pid import PIDDriveController

    env = open_env(seed, world)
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
        return list(pool.map(fn, *zip(*jobs)))

"""A controller that drives the simulated car with openpilot's model.

Twenty times a second it takes the pictures from the car's two cameras, asks
openpilot what to do, and turns the answer into steering and pedals.

``mode`` picks how much openpilot does:

  "shadow"  the built-in driver drives; openpilot only watches
  "steer"   openpilot steers; the built-in driver works the pedals
  "full"    openpilot steers and works the pedals

openpilot asks for a path curvature and an acceleration.  Curvature becomes a
steering-wheel angle through the car's wheelbase; acceleration becomes pedal
positions through a model of what the pedals do, trimmed by the measured
acceleration.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from src.controllers.longitudinal import PedalModel
from src.controllers.pid import PIDDriveController
from src.sim.control_api import DriverCommand, TelemetrySnapshot
from src.sim.device import CameraSpec, Device

from .model import OpenpilotModel

MODES = ("shadow", "steer", "full")
# The model looks at a 512 x 256 cut-out of each camera (openpilot's
# common/transformations/model.py): focal length 910 px with the horizon 47.6
# rows down for the road camera, 455 px and 151.8 rows for the wide one.  These
# two cameras take in just those cut-outs, at the same pixel size, so nothing
# is drawn that the model would not see.
ROAD_VIEW = CameraSpec(512, 418, math.degrees(2.0 * math.atan(256.0 / 910.0)))
WIDE_VIEW = CameraSpec(512, 304, math.degrees(2.0 * math.atan(256.0 / 455.0)))
DESIRES = {"left": 1, "right": 2}   # openpilot's Desire.turnLeft / turnRight
_GRAVITY = 9.81


class OpenpilotController(PIDDriveController):
    expert = False              # a model's commands are not labels

    def __init__(self, model: Optional[OpenpilotModel] = None, mode: str = "full", *,
                 road_scale: Optional[float] = None, wide_scale: Optional[float] = None, labels: bool = False,
                 turn_desires: bool = False, desire_distance: float = 30.0,
                 cruise_speed: Optional[float] = None, nudge_after: Optional[float] = 3.0,
                 nudge_speed: float = 4.0, views: bool = False, wait: bool = True) -> None:
        """
          road_scale / wide_scale: hand over the device's own cameras at this share of
            1928 x 1208, rather than the two small cut-outs the model looks at
          labels: also work out the simulator's own lane lines and path for ``last_frame``
          turn_desires: tell openpilot "turn left/right" ahead of the route's turns
          desire_distance: how far before a turn to say so [m]
          cruise_speed: openpilot may not accelerate beyond this [m/s]
          nudge_after: in "full" mode, when the car has stood still this long [s] with nothing
            to wait for, press the accelerator for it until it is doing ``nudge_speed`` [m/s],
            as a driver taps the pedal to get openpilot going again.  None: never.
          wait: wait for openpilot's answer to each frame, so a drive is the same every time
            it is run.  False never holds the simulator up: when openpilot has not finished
            with a frame, the car keeps its last command and the next frame is skipped.
          views: keep the pictures as the model saw them in ``last``
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        super().__init__(control_rate_hz=20.0)
        self.name = f"openpilot-{mode}"
        self.mode = mode
        # Only the built-in pedals follow the simulator's speed plan.
        self.controls_speed = mode != "full"
        self.openpilot = model or OpenpilotModel()
        self.road_scale, self.wide_scale = road_scale, wide_scale
        self.labels = labels
        self.wait = wait
        self.turn_desires, self.desire_distance = turn_desires, desire_distance
        self.cruise_speed = cruise_speed
        self.nudge_after, self.nudge_speed = nudge_after, nudge_speed
        self.nudges = 0             # times the accelerator was pressed for openpilot
        self._standing = 0.0
        self._nudging = False
        self._moved = False
        self.views = views
        self.device: Optional[Device] = None
        self.last: dict = {}        # openpilot's latest answer
        self.last_frame = None      # and the device frame it was given
        self.last_desire = 0
        self._trim = 0.0
        self._pedals: Optional[PedalModel] = None

    def on_attach(self) -> None:
        self.device = Device(self._env)

    def reset(self) -> None:
        super().reset()
        self.openpilot.receive()
        self.openpilot.reset()
        self.last, self.last_frame = {}, None
        self._trim = 0.0
        self._standing = 0.0
        self._nudging = False

    # -- what to tell openpilot ---------------------------------------------

    def _desire(self) -> int:
        """Turn left/right if the route turns that way within ``desire_distance``."""
        if not self.turn_desires:
            return 0
        route = getattr(getattr(self._env, "world", None), "route", None)
        projection = self._env._planner._last_projection
        if route is None or projection is None:
            return 0
        s = float(projection[0])
        for maneuver in route.maneuvers:
            if maneuver["kind"] in DESIRES and -5.0 < maneuver["s"] - s < self.desire_distance:
                return DESIRES[maneuver["kind"]]
        return 0

    # -- openpilot's answer as steering and pedals ---------------------------

    def steer_command(self, curvature: float) -> float:
        """Steer command for a path curvature [1/m], openpilot's sign (right positive)."""
        wheel = -math.atan(float(self._env.car.wheelbase_m) * curvature)   # left positive
        return self.device.command(0.0, math.degrees(wheel) * self.device.config.steer_ratio).steer

    def pedal_command(self, accel: float, should_stop: bool, telemetry: TelemetrySnapshot) -> tuple[float, float]:
        state = telemetry.state
        v = state.v_ego
        if self.cruise_speed is not None:
            accel = min(accel, 0.5 * (self.cruise_speed - v))
        if self._nudge(v, telemetry):
            self._trim = 0.0
            return 0.35, 0.0
        if should_stop:
            self._trim = 0.0
            return 0.0, 0.3
        if self._pedals is None:
            self._pedals = PedalModel.from_car(self._env.car)
        # Trim until the car accelerates as asked.
        self._trim = float(np.clip(self._trim + 2.0 * (accel - state.long_accel) * self.dt, -2.0, 2.0))
        need = accel + self._trim + self._pedals.resistance(v) + _GRAVITY * math.sin(state.pitch)
        if need >= 0.0:
            return float(np.clip(need / self._pedals.accel_at_full_throttle(v), 0.0, 1.0)), 0.0
        return 0.0, float(np.clip(-need / self._pedals.brake_decel, 0.0, 1.0))

    def _nudge(self, v: float, telemetry: TelemetrySnapshot) -> bool:
        """Whether the accelerator is being pressed for openpilot to get it moving."""
        if self.nudge_after is None:
            return False
        if self._nudging:
            self._nudging = v < self.nudge_speed
            return self._nudging
        target = telemetry.target
        waiting = target.stop_kind == "signal" and target.signal_state != "green" and target.stop_distance < 20.0
        self._standing = self._standing + self.dt if v < 0.3 and not waiting else 0.0
        # At the very start there is nothing to wait for; later, give it a moment.
        if self._standing > (self.nudge_after if self._moved else 0.0):
            self._nudging, self._standing = True, 0.0
            self._moved = True
            self.nudges += 1
        return self._nudging

    def step(self, telemetry: TelemetrySnapshot, manual: DriverCommand) -> DriverCommand:
        # openpilot works on a frame while the simulator carries on, so each
        # step collects the answer to the frame of the step before (as in a
        # car, where the picture is a moment old by the time it is acted on).
        answer = self.openpilot.receive(wait=self.wait)
        if answer is not None:
            self.last, self.last_frame = answer, self._sent_frame
        if not self.openpilot.busy:
            cfg = self.device.config
            road = ROAD_VIEW if self.road_scale is None else cfg.road_camera.scaled(self.road_scale)
            wide = WIDE_VIEW if self.wide_scale is None else cfg.wide_camera.scaled(self.wide_scale)
            frame = self.device.read(images=False, labels=self.labels)
            frame.road_image, frame.wide_image = self.device.image(road), self.device.image(wide)
            self.last_desire = self._desire()
            self.openpilot.send(frame, road.intrinsics, wide.intrinsics, desire=self.last_desire, views=self.views)
            self._sent_frame = frame

        # The built-in driver is only worked out where it is used.
        builtin = super().step(telemetry, manual) if self.mode != "full" else manual
        if self.mode == "shadow" or not self.last:
            return builtin
        steer = self.steer_command(self.last["curvature"])
        if self.mode == "steer":
            return DriverCommand(steer=steer, throttle=builtin.throttle, brake=builtin.brake)
        if manual.throttle > self.pedal_deadband or manual.brake > self.pedal_deadband:
            # The driver has the pedals; openpilot keeps steering.
            self._trim = 0.0
            self._standing = 0.0
            return DriverCommand(steer=steer, throttle=manual.throttle, brake=manual.brake)
        throttle, brake = self.pedal_command(self.last["accel"], self.last["should_stop"], telemetry)
        return DriverCommand(steer=steer, throttle=throttle, brake=brake)

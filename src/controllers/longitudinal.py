"""Speed control: follow the planned speed and acceleration with the pedals."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

from src.sim.control_api import TelemetrySnapshot

_GRAVITY = 9.81
_AIR_DENSITY = 1.225


@dataclass(frozen=True)
class PedalModel:
    """What the pedals do to the attached car.

      mass: kg
      brake_decel: deceleration at full brake, before the tyres give up [m/s^2]
      speeds / full_accel: acceleration at full throttle against speed, on a
        level road with no drag [m/s, m/s^2]
      drag_k: aerodynamic drag deceleration per (m/s)^2
      roll_c0 / roll_kv: rolling resistance, as a deceleration ``g * (c0 + kv * v)``
    """

    mass: float = 1400.0
    brake_decel: float = 12.0
    speeds: tuple = (0.0, 60.0)
    full_accel: tuple = (4.0, 1.5)
    drag_k: float = 0.0003
    roll_c0: float = 0.012
    roll_kv: float = 0.0002

    @classmethod
    def from_car(cls, car) -> "PedalModel":
        default = cls()
        mass = float(getattr(getattr(car, "body", None), "mass", default.mass))
        wheels = getattr(car, "wheels", None) or ()
        radius = float(wheels[0].radius) if wheels else 0.32
        brake_decel = 2.0 * float(getattr(car, "brake_base_torque", 4000.0)) / (radius * mass)
        speeds = np.linspace(0.0, 70.0, 36)
        full = []
        powertrain = getattr(car, "powertrain", None)
        for v in speeds:
            torque = 0.0
            if powertrain is not None:
                # Work on a copy: asking the powertrain for torque shifts gears.
                trial = copy.copy(powertrain)
                trial.current_gear = 1
                trial.reverse = False
                for _ in range(len(getattr(trial, "gear_ratios", ())) + 1):
                    torque = float(trial.compute_wheel_torque(v / radius, 1.0))
            full.append(max(torque / (radius * mass), 0.3))
        drag_k = (
            0.5 * _AIR_DENSITY * float(getattr(car, "drag_coeff", 0.3))
            * float(getattr(car, "frontal_area", 2.2)) / mass
        )
        return cls(
            mass=mass,
            brake_decel=max(brake_decel, 1.0),
            speeds=tuple(float(v) for v in speeds),
            full_accel=tuple(full),
            drag_k=drag_k,
            roll_c0=float(getattr(car, "c_rr0", default.roll_c0)),
            roll_kv=float(getattr(car, "rr_k_v", default.roll_kv)),
        )

    def accel_at_full_throttle(self, v: float) -> float:
        return float(np.interp(abs(v), self.speeds, self.full_accel))

    def resistance(self, v: float) -> float:
        """Deceleration from drag and rolling resistance at speed ``v``."""
        if abs(v) < 0.05:
            return 0.0
        return self.drag_k * v * v + _GRAVITY * (self.roll_c0 + self.roll_kv * abs(v))


@dataclass
class SpeedGains:
    """Gains of the speed loop.

      kp: m/s^2 of extra acceleration per m/s of speed error
      ki: gain of the inner loop, which trims the pedals until the measured
        acceleration matches the request [1/s]
      integral_limit: clamp on that trim [m/s^2]
      accel_filter: smoothing of the measured acceleration (0..1, higher is
        smoother)
      stop_takeover: if stopping in the distance left needs more than this
        many times the planned braking (its hardest in the preview), brake for the distance instead of
        for the plan
      stop_window: the car is held on the brake once it is at rest within
        this distance of its stop [m]
      catch_up: the most the car accelerates to catch up with a plan it has fallen behind,
        where the plan itself asks for less [m/s^2]
      catch_up_rise: how fast that request may grow [m/s^3]
      max_accel / max_decel: clamp on the requested acceleration [m/s^2]
      throttle_rate / brake_rate: fastest the pedals may move [1/s]
      coast_band: requested drive deceleration smaller than this is left to
        coasting rather than touching the brake [m/s^2]
      hold_brake: brake applied to keep the car still at a stop
      hold_speed: the car counts as stopped below this speed [m/s]
      line_speed, line_seconds: ...or has been below this one for this long, at or over the
        line it should have stopped at: so slow a roll asks for less braking than is worth
        touching the pedal for, and the car crept on over the line [m/s], [s]
      hold_rate: how fast the holding brake comes on [1/s]
      lead_seconds: how far ahead the planned acceleration is read, to cover
        the time the pedals and powertrain take to respond [s]
      release_seconds: the brake is let go when the plan starts moving within
        this long [s]
      pull_away_speed: below this, asked to speed up, the car is never braked, whatever
        the slope would give [m/s]
    """

    kp: float = 0.9
    ki: float = 2.0
    integral_limit: float = 2.0
    accel_filter: float = 0.5
    stop_takeover: float = 1.4
    stop_window: float = 0.6
    max_accel: float = 3.0
    catch_up: float = 1.5
    catch_up_rise: float = 2.0
    max_decel: float = 6.0
    throttle_rate: float = 1.6
    brake_rate: float = 2.5
    coast_band: float = 0.12
    hold_brake: float = 0.3
    hold_speed: float = 0.06
    line_speed: float = 0.5
    line_seconds: float = 1.0
    hold_rate: float = 0.5
    lead_seconds: float = 0.2
    release_seconds: float = 1.0
    pull_away_speed: float = 0.3


class SpeedController:
    """Turns the planned speed and acceleration into throttle and brake.

    The request is ``planned acceleration + feedback on the speed error``,
    plus what it takes to hold the car against the hill, drag and rolling
    resistance.  A model of the car's pedals converts that into a pedal
    position, and the pedals move at a limited rate so the car never lurches.
    """

    def __init__(self, gains: Optional[SpeedGains] = None) -> None:
        self.gains = gains or SpeedGains()
        self._default_model = PedalModel()
        self._model = self._default_model
        self._model_car = None
        self.reset()

    def reset(self) -> None:
        self._integral = 0.0
        self._throttle = 0.0
        self._brake = 0.0
        self._prev_v: Optional[float] = None
        self._accel = 0.0
        self.last_request = 0.0
        self.last_speed_error = 0.0
        self.holding = False
        self.standing = False       # holding the car still on the brake, at a stop or in a queue
        self._crept = 0.0

    def model_for(self, car) -> PedalModel:
        if car is None:
            return self._default_model
        if car is not self._model_car:
            self._model = PedalModel.from_car(car)
            self._model_car = car
        return self._model

    def step(self, telemetry: TelemetrySnapshot, car, dt: float, follow: Optional[float] = None
             ) -> tuple[float, float]:
        """Return ``(throttle, brake)`` for this control period.

        ``follow`` is the most the car may accelerate to keep its gap to what
        is ahead (see :mod:`~src.controllers.follow`); the plan is followed up
        to that.
        """

        g = self.gains
        model = self.model_for(car)
        dt = max(dt, 1e-6)
        v = telemetry.state.v_ego
        v_plan = telemetry.target.speed
        fut = telemetry.future
        a_plan = telemetry.target.long_accel
        if fut.long_accel:
            lead = int(round(g.lead_seconds / max(fut.dt, 1e-6)))
            a_plan = float(np.mean(fut.long_accel[: max(lead, 0) + 1]))

        # Standing at a stop: hold the brake until the plan pulls away.  The
        # plan at the car's own station says "stand still" for as long as the
        # car does, so look at where the plan is a moment from now.
        soon = max(2, int(round(g.release_seconds / max(fut.dt, 1e-6))))
        plan_moving = bool(fut.speed) and max(fut.speed[:soon]) > 0.05
        at_stop = telemetry.target.stop_distance < g.stop_window
        creeping = 0.0 < v < g.line_speed and telemetry.target.stop_distance < 0.05
        self._crept = self._crept + dt if creeping else 0.0
        if self._crept > g.line_seconds:
            self.holding = True
        elif abs(v) < g.hold_speed and (at_stop or (not plan_moving and v_plan < 0.15)):
            self.holding = True
        elif plan_moving and not at_stop:
            self.holding = False
        if plan_moving and not at_stop and abs(v) < 1.0 and fut.long_accel:
            # At a crawl the plan under the car barely moves; follow the plan
            # of the next moment instead, so the car gets going.
            a_plan = max(a_plan, float(np.mean(fut.long_accel[:soon])))

        # Measured acceleration, from the change in speed between periods.
        if self._prev_v is not None:
            raw = (v - self._prev_v) / dt
            self._accel += (1.0 - g.accel_filter) * (raw - self._accel)
        self._prev_v = v

        # Stopped behind something that is not moving off: stand on the brake.
        queued = follow is not None and follow <= 0.0 and abs(v) < g.hold_speed
        self.standing = bool(self.holding or queued)
        if self.standing:
            self._integral = 0.0
            throttle_goal, brake_goal = 0.0, g.hold_brake
            self.last_request = 0.0
            self.last_speed_error = v_plan - v
        else:
            error = v_plan - v
            request = a_plan + g.kp * error
            if error > 0.0:
                # Behind the plan (held back to pass something, and now let go): caught up
                # with at a relaxed rate, not at everything the engine has.
                request = min(request, max(a_plan, g.catch_up))
                # ...and come up to gently: let go at a crawl, the pedal model overshot.
                request = min(request, max(self.last_request, 0.0) + g.catch_up_rise * dt)
            # Safety net for the last metres before a stop: never brake less
            # than stopping in the distance left takes.
            dist = telemetry.target.stop_distance
            if math.isfinite(dist) and v > 0.5:
                needed = -v * v / (2.0 * max(dist, 0.25))
                hardest = min(min(fut.long_accel), -1.0) if fut.long_accel else -1.0
                if needed < g.stop_takeover * hardest:
                    request = min(request, needed)
            if follow is not None:
                request = min(request, follow)
            request = max(-g.max_decel, min(g.max_accel, request))
            # Trim until the car really accelerates as requested: this absorbs
            # hills the pitch does not explain, wind, and pedal model error.
            # At a standstill there is nothing to measure it by: start afresh,
            # or a trim left from braking hard holds the car where it stopped.
            if abs(v) < g.hold_speed:
                self._integral = 0.0
            if abs(v) > 0.3:
                self._integral += g.ki * (request - self._accel) * dt
                self._integral = max(-g.integral_limit, min(g.integral_limit, self._integral))
            self.last_request = request
            self.last_speed_error = error
            # What the wheels have to supply on top of hill and resistance.
            drive = (
                request + self._integral
                + _GRAVITY * math.sin(telemetry.state.pitch) + model.resistance(v)
            )
            if drive >= 0.0:
                throttle_goal = drive / max(model.accel_at_full_throttle(v), 1e-3)
                brake_goal = 0.0
            elif request > 0.0 and abs(v) < g.pull_away_speed:
                # Pulling away downhill: the slope gives more than is asked, but only once the
                # car rolls, and a brake (however light) holds a car that stands.  Off the brake
                # and let it go.  (A touch of brake kept for the slope had the car stand at a
                # green light on a hill for good.)
                throttle_goal, brake_goal = 0.0, 0.0
            elif drive > -g.coast_band:
                throttle_goal, brake_goal = 0.0, 0.0
            else:
                throttle_goal = 0.0
                brake_goal = (-drive - g.coast_band) / model.brake_decel
        throttle_goal = max(0.0, min(1.0, throttle_goal))
        brake_goal = max(0.0, min(1.0, brake_goal))

        t_step = g.throttle_rate * dt
        b_step = (g.hold_rate if self.holding or queued else g.brake_rate) * dt
        self._throttle += max(-2.0 * t_step, min(t_step, throttle_goal - self._throttle))
        self._brake += max(-b_step, min(b_step, brake_goal - self._brake))
        if self._brake > 1e-3:
            self._throttle = 0.0
        return self._throttle, self._brake


__all__ = ["PedalModel", "SpeedController", "SpeedGains"]

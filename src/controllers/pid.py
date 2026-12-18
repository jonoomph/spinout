"""Lateral-acceleration PID steering controller with curvature feedforward."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

from .controller import BaseController
from .follow import FollowGains, Lead, LeadFinder, follow_accel
from .hazards import VEHICLE, Decider, Decision, Gains, Path, Turns
from .longitudinal import SpeedController, SpeedGains
from .overtake import PassGains, Passer, RouteAhead
from src.sim.indicators import route_signals, signal_at
from src.sim.lane_move import Nudge, nudge_length
from src.sim.blindspot import blind_spot
from src.sim.carmodel import mount_pose
from src.sim.control_api import DriverCommand, TelemetrySnapshot

# Feedforward lead time.  The car's yaw response lags the steering input by a
# time that grows roughly linearly with speed, so the feedforward reads the path
# curvature that far ahead: 0.3 s at <=20 mph, scaling to 0.75 s at 60 mph.
_LEAD_SECS_LO: float = 0.3
_LEAD_SECS_HI: float = 0.75
_LEAD_V_LO: float = 20.0 * 0.44704
_LEAD_V_HI: float = 60.0 * 0.44704
# Time constant of the filter on the measured sideways speed of the body.
_SLIP_FILTER_SECS: float = 0.1
# The measured sideways speed is used up to the first speed and the
# steady-turn estimate from the second [m/s], blending in between.
_SLIP_MEASURED_BELOW = (6.0, 10.0)
# Below this speed the measured sideways speed is faded out.
_SLIP_MIN_SPEED: float = 1.5
# Part of the lead that does not shrink with speed: half a control period.
_LEAD_HOLD_SECS: float = 0.05
# The preview is averaged over lead * (1 +/- this fraction) to smooth kinks.
_LEAD_WINDOW_FRAC: float = 0.5

# Yaw response lag of the car per unit speed [s per m/s]; measured from step
# steers (about 0.1 s at 10 mph, 0.45 s at 40 mph, 0.7 s at 60 mph).
_YAW_LAG_PER_SPEED: float = 1.0 / 40.0

# The car is still at a stop line it has been let go from until it has moved this far on [m].
_AT_LINE_M: float = 2.5


def stops_ahead(stops, s_now: float, will_stop=None):
    """How far on the plan stops the car anyway, and how far on the next stop line is [m].

    ``stops`` are the planner's ``StopPoint``s.  The first is the nearest stop sign, end of
    the route, or signal the car is stopping for (``will_stop(stop)``; left out, any signal);
    the second the nearest stop sign or signal whatever it shows, nothing while the car is
    still standing at one it may leave.  inf for none.
    """
    stop, line = math.inf, math.inf
    for p in stops:
        if p.kind not in ("stop_sign", "signal", "end") or not p.known:
            continue
        if p.cleared:
            # Free to go, but still standing at the line: that is where it waits for a gap.
            if p.kind != "end" and abs(float(p.s) - s_now) < _AT_LINE_M:
                line = 0.0
            continue
        ahead = max(float(p.s) - s_now, 0.0)
        if p.kind != "end":
            line = min(line, ahead)
        if p.kind != "signal" or will_stop is None or will_stop(p):
            stop = min(stop, ahead)
    return stop, line


_GRAVITY: float = 9.81
# Dry-road tyre friction coefficient used by the physics tyre model.
_TIRE_MU: float = 1.2
# How far out of its line [m] the car must be, round something, before its way back waits on the
# blind-spot monitor (a small easing over within its lane does not).
HOLD_OUT_FROM = 0.8

# Fraction of axle grip beyond which the tyre model is treated as saturated.
_MAX_GRIP_USAGE: float = 0.95
# Below this speed steering cannot produce a meaningful lateral acceleration.
_MIN_STEER_SPEED: float = 0.5
# Below this speed the feedback closes the error per metre, not per second.
_LOW_SPEED_REF: float = 5.0


@dataclass(frozen=True)
class SteeringModel:
    """Steady-state bicycle model of the car the controller is steering.

    Built from the attached car so the controller can convert a lateral
    acceleration request into a steer command at any speed.

      max_steer_rad: road-wheel angle at full steer command and zero speed
      speed_steer_scale: speed at which the physics halves that angle [m/s]
      wheelbase_m: front to rear axle distance
      cg_to_rear_m: centre of gravity to rear axle distance
      rear_stiffness: rear tyre lateral stiffness ``k`` (0 disables sideslip)
      rear_grip: lateral acceleration the rear axle can hold [m/s^2]

    The physics tyre model is ``F_lat = mu * load * (width / 0.2) * tanh(k *
    slip)``, so the rear axle carrying its share of a lateral acceleration
    ``a`` runs at ``slip = atanh(a / grip) / k`` with ``grip = g * mu * width /
    0.2``.
    """

    max_steer_rad: float = math.radians(30.0)
    speed_steer_scale: float = 10.0
    wheelbase_m: float = 2.7
    cg_to_rear_m: float = 0.0
    rear_stiffness: float = 0.0
    rear_grip: float = _GRAVITY * _TIRE_MU

    @classmethod
    def from_car(cls, car) -> "SteeringModel":
        """Derive the model from a physics ``Car``."""
        default = cls()
        wheelbase = float(getattr(car, "wheelbase_m", default.wheelbase_m))
        front_pct = float((getattr(car, "weight_distribution", None) or {}).get("front", 0.0)) / 100.0
        rear_widths = [
            float(w.width) for w in (getattr(car, "wheels", None) or ()) if not w.is_front
        ]
        rear_grip = default.rear_grip
        if rear_widths:
            rear_grip *= (sum(rear_widths) / len(rear_widths)) / 0.2
        return cls(
            max_steer_rad=float(getattr(car, "max_steer_angle", default.max_steer_rad)),
            speed_steer_scale=float(getattr(car, "speed_steer_scale", default.speed_steer_scale)),
            wheelbase_m=wheelbase,
            cg_to_rear_m=wheelbase * front_pct,
            rear_stiffness=float(getattr(car, "lat_stiffness", 0.0)),
            rear_grip=rear_grip,
        )

    def steer_gain(self, v_ego: float) -> float:
        """Lateral acceleration per unit steer command in a steady turn [m/s^2].

        Kinematic bicycle model: a road-wheel angle ``delta`` gives ``lat_accel
        = v^2 * delta / L``, and the physics scales the angle available at full
        steer by ``1 / (1 + v / speed_steer_scale)``.  Tyre slip makes the real
        car turn a little more than this at speed; the controller's inner
        lateral-acceleration loop absorbs that difference.
        """
        v = abs(v_ego)
        angle = self.max_steer_rad / (1.0 + v / max(self.speed_steer_scale, 1e-6))
        return v * v * angle / self.wheelbase_m

    def sideslip_rate(self, v_ego: float, lat_accel: float) -> float:
        """Body lateral velocity (left-positive) in a steady turn [m/s].

        The centre of gravity leads the rear axle, which swings it into the
        turn, while the rear slip angle swings it out:
        ``beta = b * a / v^2 - rear_slip``.
        """
        v = abs(v_ego)
        if v < _MIN_STEER_SPEED:
            return 0.0
        rear_slip = 0.0
        if self.rear_stiffness > 0.0 and self.rear_grip > 0.0:
            usage = max(-_MAX_GRIP_USAGE, min(_MAX_GRIP_USAGE, lat_accel / self.rear_grip))
            rear_slip = math.atanh(usage) / self.rear_stiffness
        return self.cg_to_rear_m * lat_accel / v - rear_slip * v


@dataclass
class PIDGains:
    """Gains for lateral-error feedback plus curvature feedforward.

    The controller works in lateral-acceleration units and converts the result
    to a steer command with the speed-dependent steering gain of the car::

        lat_accel_cmd = ff + p + i + d          [m/s^2]
        steer         = lat_accel_cmd / steer_gain(v_ego)

    Feedback is a pole placement on the lateral-error dynamics
    ``e'' = lat_accel``: ``kp = w^2`` and ``kd = 2*zeta*w``.

      kp: m/s^2 per metre of lateral error
      ki: m/s^2 per metre-second of accumulated lateral error
      kd: m/s^2 per m/s of lateral error rate
      k_ff: scale on the planned path lateral acceleration (1.0 = exact)
      k_roll: metres of error per m/s^2 of roll-lateral-accel tracking error
      k_roll_ff: m/s^2 per m/s^2 of previewed upcoming road-roll lateral accel
      k_lat: gain of the inner loop on lateral-acceleration tracking error
      k_slip: scale on the expected steady-turn sideslip removed from the rate
      integral_limit: clamp on the integral term [m/s^2]
      integral_zone: integrate only while |lateral error| is below this [m]
      max_feedback_accel: clamp on p + i + d [m/s^2]

    Roll sign conventions:
      positive roll_lataccel means the road/body roll induces leftward lateral
      acceleration, so positive ``k_roll_ff`` adds left steer in anticipation.
    """
    kp: float = 2.25
    ki: float = 0.0
    kd: float = 3.6
    k_ff: float = 1.0
    k_roll: float = 0.06
    k_roll_ff: float = 0.75
    k_lat: float = 1.0
    k_slip: float = 1.0
    integral_limit: float = 1.0
    integral_zone: float = 0.5
    max_feedback_accel: float = 5.0


class PIDSteeringController(BaseController):
    """Lateral-acceleration PID controller with curvature feedforward.

    Feedback holds the car on its reference path using lateral/heading error.
    Feedforward adds the steering needed for the planned road curvature so the
    controller does not have to wait for tracking error before turning.

    The controller tracks the *driving line* reported in the telemetry.  When
    the car is away from the road line, the simulator's planner draws that line
    as a comfortable S-curve from under the car back to the road, so the
    controller never has to steer straight at a distant target.

    Sign conventions (left-positive):
      lateral_error > 0 → car is left of path → needs right steer (negative)
      positive lat_accel → accelerating left
      positive feedforward → road curves left → needs left steer (positive)
    """

    def __init__(
        self,
        gains: Optional[PIDGains] = None,
        steer_limit: float = 1.0,
        control_rate_hz: float = 10.0,
    ) -> None:
        super().__init__("pid", control_rate_hz=control_rate_hz, preview_rate_hz=control_rate_hz)
        self.gains = gains or PIDGains()
        self.steer_limit = steer_limit

        self._integral: float = 0.0
        self._prev_de_dt: Optional[float] = None
        self._slip_rate: Optional[float] = None
        self._default_model = SteeringModel()
        self._model = self._default_model
        self._model_car = None

        # Diagnostics kept for logging and tests (terms are in m/s^2).
        self._last_target_lat: float = 0.0
        self._last_base_target_lat: float = 0.0
        self._last_lateral_term: float = 0.0
        self._last_pid_error: float = 0.0
        self._last_p_term: float = 0.0
        self._last_i_term: float = 0.0
        self._last_d_term: float = 0.0
        self._last_pid_out: float = 0.0
        self._last_ff: float = 0.0
        self._last_de_dt: float = 0.0
        self._last_integral_state: float = 0.0
        self._last_steer_gain: float = 0.0

    def reset(self) -> None:  # type: ignore[override]
        self._integral = 0.0
        self._prev_de_dt = None
        self._slip_rate = None
        self._last_target_lat = self._last_base_target_lat = 0.0
        self._last_lateral_term = self._last_pid_error = 0.0
        self._last_p_term = self._last_i_term = self._last_d_term = 0.0
        self._last_pid_out = self._last_ff = 0.0
        self._last_de_dt = self._last_integral_state = 0.0
        self._last_steer_gain = 0.0

    def on_disable(self) -> None:  # type: ignore[override]
        self.reset()

    # ------------------------------------------------------------------
    # Plant model

    @property
    def model(self) -> SteeringModel:
        """Steering model of the attached car (rebuilt if the car changes)."""
        car = getattr(self._env, "car", None)
        if car is None:
            return self._default_model
        if car is not self._model_car:
            self._model = SteeringModel.from_car(car)
            self._model_car = car
        return self._model

    def steer_gain(self, v_ego: float) -> float:
        """Steady-state lateral acceleration per unit steer command [m/s^2]."""
        return self.model.steer_gain(v_ego)

    # ------------------------------------------------------------------
    # Feedforward

    def _lead_seconds(self, v_ego: float) -> float:
        if v_ego < _LEAD_V_LO:
            # The lead covers the car's yaw lag plus the hold of one control
            # period.  The lag shrinks with speed, so in a slow junction turn a
            # full 0.3 s would start the turn early and cut the corner.
            lag = _LEAD_HOLD_SECS + _YAW_LAG_PER_SPEED * max(v_ego, 0.0)
            return _LEAD_SECS_LO * lag / (_LEAD_HOLD_SECS + _YAW_LAG_PER_SPEED * _LEAD_V_LO)
        speed = min(max(v_ego, _LEAD_V_LO), _LEAD_V_HI)
        frac = (speed - _LEAD_V_LO) / (_LEAD_V_HI - _LEAD_V_LO)
        return _LEAD_SECS_LO + frac * (_LEAD_SECS_HI - _LEAD_SECS_LO)

    def _preview_window(self, telemetry: TelemetrySnapshot, available: int) -> slice:
        """Preview samples covering the feedforward lead window.

        Planner samples are spaced by ``plan_speed * dt`` along the path, so
        the window is converted from time-at-actual-speed to sample indices.
        """
        v_ego = abs(telemetry.state.v_ego)
        lead = self._lead_seconds(v_ego)
        preview_dt = telemetry.future.dt if telemetry.future.dt > 0.0 else 0.1
        plan_speed = telemetry.future.speed[0] if telemetry.future.speed else 0.0
        ratio = v_ego / plan_speed if plan_speed > 0.5 else 1.0
        scale = ratio / preview_dt
        lo = int(round(lead * (1.0 - _LEAD_WINDOW_FRAC) * scale))
        hi = int(round(lead * (1.0 + _LEAD_WINDOW_FRAC) * scale))
        lo = max(0, min(lo, available - 1))
        hi = max(lo + 1, min(hi + 1, available))
        return slice(lo, hi)

    def _lead_average(self, telemetry: TelemetrySnapshot, values) -> Optional[float]:
        """Average of a previewed quantity over the lead window ahead of the car.

        The window is a stretch of road (lead time times the car's speed, half
        as much again either side), read off the preview by distance.
        """
        dist = telemetry.future.distance or ()
        if len(dist) < 2 or len(dist) != len(values):
            return None
        v_ego = abs(telemetry.state.v_ego)
        lead = self._lead_seconds(v_ego) * v_ego
        at = np.linspace(lead * (1.0 - _LEAD_WINDOW_FRAC), lead * (1.0 + _LEAD_WINDOW_FRAC), 7)
        return float(np.mean(np.interp(at, dist, values)))

    def _feedforward_lat_accel(self, telemetry: TelemetrySnapshot) -> float:
        """Lateral acceleration needed to follow the previewed path curvature.

        The curvature a short way ahead of the car (further at speed), times
        the square of the speed the car is actually doing.
        """
        fut = telemetry.future.lat_accel or ()
        if not fut:
            return telemetry.target.lat_accel

        v = telemetry.state.v_ego
        curvature = self._lead_average(telemetry, telemetry.future.curvature or ())
        if curvature is not None:
            return curvature * v * v

        # Older previews carry no curvature: recover it from the planned
        # lateral acceleration and speed.
        window = self._preview_window(telemetry, len(fut))
        lat = fut[window]
        plan_speed = (telemetry.future.speed or ())[window]
        if len(plan_speed) != len(lat):
            return float(np.mean(lat))
        curvature = [a / (spd * spd) if spd > 0.5 else 0.0 for a, spd in zip(lat, plan_speed)]
        return float(np.mean(curvature)) * v * v

    def _path_lat_accel(self, telemetry: TelemetrySnapshot) -> float:
        """Lateral acceleration of the path at the car's position and speed."""
        v = telemetry.state.v_ego
        if telemetry.future.curvature:
            return telemetry.target.curvature * v * v
        plan_speed = telemetry.target.speed
        if plan_speed <= 0.5:
            return 0.0
        return telemetry.target.lat_accel / (plan_speed * plan_speed) * v * v

    def _sideslip_rate(self, telemetry: TelemetrySnapshot, model: SteeringModel, path_lat: float) -> float:
        """Sideways speed of the body (left-positive) [m/s].

        Measured when the telemetry carries it.  The steady-turn estimate is
        only right once a turn has settled: going into and out of a tight
        junction turn the body's drift builds and fades over a second or so,
        and an estimate that jumps with the path's curvature shows up as a
        large false error rate that throws the wheel the wrong way.
        """
        v_ego = telemetry.state.v_ego
        measured = telemetry.state.lat_velocity
        if measured == 0.0 and abs(telemetry.state.yaw_rate) <= 1e-9:
            return model.sideslip_rate(v_ego, path_lat)
        # Body roll over bumps also moves the centre of gravity sideways; a
        # short filter keeps that from reaching the wheel.
        dt = max(self.dt or 0.1, 1e-6)
        blend = dt / (_SLIP_FILTER_SECS + dt)
        previous = measured if self._slip_rate is None else self._slip_rate
        self._slip_rate = previous + blend * (measured - previous)
        # Nearly stopped, the body still jiggles on its springs by a few
        # millimetres a second, which is nothing to steer against (and, divided
        # by a vanishing steering gain, would rattle the wheel lock to lock).
        moving = min(1.0, max(v_ego, 0.0) / _SLIP_MIN_SPEED)
        slow = self._slip_rate * moving * moving
        # At speed turns build gradually and the steady-turn estimate is right,
        # and smoother than a measurement: hand over to it above town speeds.
        fast = min(1.0, max(0.0, (abs(v_ego) - _SLIP_MEASURED_BELOW[0])
                            / (_SLIP_MEASURED_BELOW[1] - _SLIP_MEASURED_BELOW[0])))
        return slow + fast * (model.sideslip_rate(v_ego, path_lat) - slow)

    def _feedforward_roll_lat_accel(self, telemetry: TelemetrySnapshot) -> float:
        fut = telemetry.future.roll_lataccel or ()
        if not fut:
            return telemetry.target.roll_lataccel

        by_distance = self._lead_average(telemetry, fut)
        if by_distance is not None:
            return by_distance
        return float(np.mean(fut[self._preview_window(telemetry, len(fut))]))

    # ------------------------------------------------------------------

    def step(self, telemetry: TelemetrySnapshot, manual: DriverCommand) -> DriverCommand:
        if not self.enabled:
            return manual

        g = self.gains
        dt = max(self.dt or 0.1, 1e-6)
        v_ego = telemetry.state.v_ego
        v_abs = abs(v_ego)

        model = self.model
        path_lat = self._path_lat_accel(telemetry)
        lat_meas = -v_ego * telemetry.state.yaw_rate

        # Below ``_LOW_SPEED_REF`` everything except the path's own curvature
        # is scaled down with speed.  A steer command is the requested lateral
        # acceleration divided by ``steer_gain``, which shrinks with speed
        # squared: following a curve needs the same wheel angle at any speed,
        # but a fixed request (such as holding the car against the road's
        # crown) would otherwise put the wheels on full lock at a standstill.
        # Rolling backwards counts as stopped.
        slow = min(1.0, max(v_ego, 0.0) / _LOW_SPEED_REF)

        base = self._feedforward_lat_accel(telemetry)
        roll_ff_base = self._feedforward_roll_lat_accel(telemetry)
        ff = g.k_ff * base + g.k_roll_ff * slow * slow * roll_ff_base

        # Error to the driving line.  The rate is known from the heading error,
        # so there is no need to differentiate the (sampled, noisy) error.  In
        # a turn the body carries a steady sideslip, so a car tracking the line
        # perfectly still shows a heading error; remove that expected part.
        e = telemetry.target.lateral_error + g.k_roll * (
            telemetry.state.roll_lataccel - telemetry.target.roll_lataccel
        )
        de_dt = v_ego * math.sin(telemetry.target.heading_error) + g.k_slip * (
            self._sideslip_rate(telemetry, model, path_lat)
        )

        # Average the rate over two control periods.  At low speed the heading
        # answers a steer change within one period, and that immediate echo
        # would otherwise bounce the command back and forth every sample.
        rate = de_dt if self._prev_de_dt is None else 0.5 * (de_dt + self._prev_de_dt)
        self._prev_de_dt = de_dt

        # The gains set how fast the error closes in time.  At walking pace
        # that would mean swinging the wheel lock to lock for a few centimetres
        # of error, so below ``_LOW_SPEED_REF`` close the error over a fixed
        # distance instead (the response slows down with the car).
        p_term = -g.kp * slow * slow * e
        d_term = -g.kd * slow * rate

        # Integrate only near the path (so a transient does not wind up) and
        # keep the stored state bounded by the term limit.
        if g.ki > 0.0:
            if abs(e) <= g.integral_zone:
                i_max = g.integral_limit / g.ki
                self._integral = max(-i_max, min(i_max, self._integral + e * dt))
        else:
            self._integral = 0.0
        i_term = -g.ki * slow * slow * self._integral

        correction = p_term + i_term + d_term
        correction = max(-g.max_feedback_accel, min(g.max_feedback_accel, correction))

        # Inner lateral-acceleration loop: the yaw response lags the steering
        # input (more so at speed), so push harder while the measured turn rate
        # is behind the request and back off once it catches up.
        # Only the part of the lag longer than one control period is worth
        # compensating: at low speed the car already responds within a period,
        # and feeding back a one-sample-old measurement would make it chatter.
        lat_cmd = ff + correction
        yaw_lag = _YAW_LAG_PER_SPEED * v_abs
        lag_fraction = max(0.0, 1.0 - dt / yaw_lag) if yaw_lag > 1e-6 else 0.0
        lat_cmd += g.k_lat * lag_fraction * (lat_cmd - lat_meas)

        gain = model.steer_gain(v_ego)
        raw = lat_cmd / gain if gain > 1e-6 else 0.0
        if v_ego < 0.0:
            # Rolling backwards the steering works the other way round; ease
            # off to straight wheels rather than fight it.
            raw *= max(0.0, 1.0 + v_ego)
        steer = max(-self.steer_limit, min(self.steer_limit, raw))

        self._last_base_target_lat = base
        self._last_target_lat = base
        self._last_pid_error = e
        self._last_p_term = p_term
        self._last_i_term = i_term
        self._last_d_term = d_term
        self._last_pid_out = correction
        self._last_ff = ff
        self._last_lateral_term = correction
        self._last_de_dt = de_dt
        self._last_integral_state = self._integral
        self._last_steer_gain = gain

        return DriverCommand(steer=steer, throttle=manual.throttle, brake=manual.brake)


class PIDDriveController(PIDSteeringController):
    """Steers along the driving line and follows the speed plan with the pedals.

    Steering is the lateral PID above.  Speed is handled by
    :class:`~src.controllers.longitudinal.SpeedController`, which tracks the
    planned speed and acceleration: slowing for bends, stopping at stop signs
    and red lights, and pulling away again gently.

    It is also an adaptive cruise control: it picks out whatever is
    ahead in the car's path (:mod:`~src.controllers.follow`), and the car
    matches its speed and keeps a time gap behind it, down to a standstill.
    ``lead`` is what it is following, if anything.

    Everything else on the road is one decision a control period
    (:mod:`~src.controllers.hazards`): whether anything will be where the car
    will be, and the least that keeps clear of it.  All of it comes from what
    a driver could see (:mod:`src.sim.truth`), never from inside the simulator.

    Held up by a slower car where there is an open lane beside it and nothing
    on the route coming up, it signals, moves over, passes and comes back
    (:mod:`~src.controllers.overtake`).

    While the driver presses a pedal the driver's pedals are used instead.
    """

    #: Tells the simulator this controller follows the speed plan.
    controls_speed = True
    expert = True               # its commands are the labels a model learns from (see sim/device.py)

    def __init__(
        self,
        gains: Optional[PIDGains] = None,
        speed_gains: Optional[SpeedGains] = None,
        steer_limit: float = 1.0,
        control_rate_hz: float = 10.0,
        pedal_deadband: float = 0.02,
        follow_gains: Optional[FollowGains] = None,
        pass_gains: Optional[PassGains] = None,
        hazard_gains: Optional[Gains] = None,
    ) -> None:
        super().__init__(gains, steer_limit=steer_limit, control_rate_hz=control_rate_hz)
        self.name = "pid-drive"
        self.speed = SpeedController(speed_gains)
        self.pedal_deadband = pedal_deadband
        self.leads = LeadFinder(follow_gains)
        self.passer = Passer(pass_gains)
        self.decider = Decider(hazard_gains)
        self.turns = Turns()
        # The road users weighed this step.
        self._avoid_users = None
        self._road: Optional[RouteAhead] = None
        self._signalled = ""
        self._spans = None              # the route, and where along it the signal is on
        self.lead: Optional[Lead] = None
        #: True while the lead, not the plan, sets the car's speed.
        self.following = False

    def reset(self) -> None:  # type: ignore[override]
        super().reset()
        self.speed.reset()
        self.leads.reset()
        self._keep_clear_off()
        self._end_pass()
        self.lead, self.following = None, False

    def disable(self) -> None:  # type: ignore[override]
        super().disable()
        self._keep_clear_off()
        self._end_pass()

    def _end_pass(self) -> None:
        self.passer.reset()
        planner = getattr(getattr(self, "_env", None), "_planner", None)
        if planner is not None:
            planner.lane_move = None
        self._signal("")

    def _signal(self, side: str) -> None:
        """Work the indicator for a pass (and leave alone one set by anyone else)."""
        env = getattr(self, "_env", None)
        if env is None or not hasattr(env, "set_turn_signal") or side == self._signalled:
            return
        if side or getattr(env, "turn_signal", "") == self._signalled:
            env.set_turn_signal(side)
        self._signalled = side

    def _pass(self, telemetry: TelemetrySnapshot, dt: float) -> None:
        """Pull out round a slow car, or come back, as the passer decides."""
        env = self._env
        planner = getattr(env, "_planner", None)
        route = getattr(getattr(env, "world", None), "route", None)
        if planner is None or route is None or planner._last_projection is None:
            return
        if self._road is None or self._road.route is not route:
            self._road = RouteAhead(route)
        s = float(planner._last_projection[0])
        want = planner._speed_limit_at(s) * float(planner.comfort.limit_factor)
        seen = blind_spot(env)
        move = self.passer.step(s=s, v=telemetry.state.v_ego, want=want, lead=self.lead,
                                seen=self.leads.seen, road=self._road, line_shift=planner.nudge_at(s), dt=dt,
                                blindspot=(seen.left, seen.right))
        planner.lane_move = move
        side = ""
        if move is not None:
            change = move.changing(s, reach=max(3.0 * telemetry.state.v_ego, 30.0))
            if change is not None:
                side = change[0]
        if not side:
            # The route's own turns and lane changes: on in good time, off once done.
            if self._spans is None or self._spans[0] is not route:
                self._spans = (route, route_signals(route))
            side = {1: "left", -1: "right"}.get(signal_at(self._spans[1], s), "")
        self._signal(side)

    def _keep_clear_off(self) -> None:
        self.decider.reset()
        self.turns.reset()
        planner = getattr(getattr(self, "_env", None), "_planner", None)
        if planner is not None:
            planner.nudge = None
            if planner._last_projection is not None:
                planner.speed.set_hazards({})

    def _kerb_room(self, s0: float, s1: float) -> float:
        """Least room from the route's line to a kerb on the car's own side between two stations."""
        route = getattr(getattr(self._env, "world", None), "route", None)
        over = getattr(route, "kerb_room_over", None)
        return math.inf if over is None else over(s0, s1)

    def _far_room(self, s0: float, s1: float) -> float:
        """Least room from the route's line to the paved edge across the road between two stations."""
        route = getattr(getattr(self._env, "world", None), "route", None)
        over = getattr(route, "far_room_over", None)
        return 0.0 if over is None else over(s0, s1)

    def _keep_clear(self, telemetry: TelemetrySnapshot, dt: float) -> Decision:
        """The one decision about everything else on the road, put into the plan."""
        env = self._env
        planner = getattr(env, "_planner", None)
        if planner is None or planner._last_projection is None:
            return Decision()
        s, v = float(planner._last_projection[0]), telemetry.state.v_ego
        want = planner._speed_limit_at(s) * float(planner.comfort.limit_factor)
        side = float(getattr(getattr(getattr(env, "world", None), "convention", None), "side_sign", -1.0))
        speed = planner.speed
        now = float(getattr(planner, "_time", 0.0))
        stop, line = stops_ahead(planner.stops, s, lambda p: speed._signal_wants_stop(p, s, v, now))
        known = self.leads.truth.known
        path = self._path(planner, s, max(v, want)) if len(known.uid) else None
        pace = None
        if path is not None and speed.ready:
            ahead = np.arange(0.0, self.decider.gains.reach + 1e-9, 2.0)
            pace = (ahead, np.interp(s + ahead, speed.s, speed.cap))
        self.decider.grip(getattr(planner, "tyres", None))
        decision = self.decider.step(known, path, s, v, want, side, dt, kerb=self._kerb_room, far=self._far_room,
                                     stop_ahead=stop, line_ahead=line, lines=self._lines(now) if path is not None else None,
                                     pace=pace)
        decision.nudge = self._hold_out(decision.nudge, s, v)
        planner.nudge = decision.nudge
        speed.set_hazards({who: s + ahead for who, ahead in (decision.stops or {}).items()})
        self._take_turns(v, dt)
        speed.may_go = lambda stop_point: self.turns.clear
        return decision

    def _hold_out(self, nudge, s: float, v: float):
        """Out of the lane round something, and about to come back: not while the blind-spot
        monitor shows a vehicle beside the car, or coming up fast, on the side it would come
        back to.  The line is held where it is a moment longer, and comes back once that side
        is clear.  (Coming back for something coming the other way is not held: that is the
        greater danger, and whoever is beside must make room.)"""
        if nudge is None or self.decider.reason == "back into lane for oncoming traffic":
            return nudge
        here = float(nudge.sample(s)[0])
        if abs(here) < HOLD_OUT_FROM:
            return nudge
        later = float(nudge.sample(s + max(2.0 * v, 8.0))[0])
        if abs(later) > abs(here) - 0.2:
            return nudge                                     # not on its way back
        seen = blind_spot(self._env)
        if not (seen.right if here > 0.0 else seen.left):
            return nudge
        held = Nudge(start_s=s, start_offset=here, offset=here, length=1.0, back_s=s + max(v, 4.0),
                     back_length=float(nudge_length(here, v, self.decider.gains.lat_accel)))
        self.decider.nudge = held
        self.decider.reason = "waiting for a gap to get back in"
        return held

    def _path(self, planner, s: float, speed: float) -> Optional[Path]:
        """The road's own line ahead, about the front of the car (without what the decider has eased it over)."""
        g = self.decider.gains
        lo = max(float(planner.s[0]), s - 10.0)
        line = np.asarray(planner.driving_line_points(lo, s + min(g.reach, 2.0 * speed * g.horizon + 40.0), step=1.0))
        if line.ndim != 2 or len(line) < 2:
            return None
        nose, forward, right, _ = mount_pose(self._env.car, "radar")
        fw = np.array([forward[0], forward[2]])
        fw /= max(float(np.linalg.norm(fw)), 1e-9)
        rt = np.array([right[0], right[2]])
        rt /= max(float(np.linalg.norm(rt)), 1e-9)
        points, normal = line[:, :2], line[:, 2:4]
        if planner.nudge is not None:
            points = points - normal * np.array([planner.nudge_at(lo + k) for k in range(len(line))])[:, None]
        rel = points - np.array([nose[0], nose[2]])
        return Path(np.column_stack([rel @ fw, -(rel @ rt)]), np.column_stack([normal @ fw, -(normal @ rt)]))

    def _lines(self, now: float) -> Optional[np.ndarray]:
        """The stop lines others must stop at now, as far as the driver can tell (see
        ``RoadSigns.must_stop``), about the car."""
        traffic = getattr(self._env, "traffic", None)
        where = getattr(traffic, "control_lines", None)
        signs = getattr(self._env, "road_signs", None)
        if where is None or not len(where) or signs is None:
            return None
        nose, forward, right, _ = mount_pose(self._env.car, "radar")
        near = np.flatnonzero(np.hypot(where[:, 0] - nose[0], where[:, 1] - nose[2]) < self.decider.gains.reach)
        near = np.array([j for j in near if signs.must_stop(traffic.control_refs[j], now)], dtype=int)
        if not near.size:
            return None
        fw = np.array([forward[0], forward[2]])
        fw /= max(float(np.linalg.norm(fw)), 1e-9)
        rt = np.array([right[0], right[2]])
        rt /= max(float(np.linalg.norm(rt)), 1e-9)
        rel, way = where[near, :2] - np.array([nose[0], nose[2]]), where[near, 2:4]
        return np.column_stack([rel @ fw, -(rel @ rt), way @ fw, -(way @ rt)])

    def _take_turns(self, v: float, dt: float) -> None:
        """Whose turn it is where every road has a stop sign, from the vehicles the driver knows of."""
        env = self._env
        lines = getattr(getattr(env, "traffic", None), "lines", None)       # where the map's stop lines are
        known = self.leads.truth.known
        nose, forward, right, _ = mount_pose(env.car, "radar")
        fw = np.array([forward[0], forward[2]])
        fw /= max(float(np.linalg.norm(fw)), 1e-9)
        rt = np.array([right[0], right[2]])
        rt /= max(float(np.linalg.norm(rt)), 1e-9)
        cars = known.take(known.kind == VEHICLE)
        where = np.array([nose[0], nose[2]])[None, :] + cars.centre_ahead[:, None] * fw - cars.centre_left[:, None] * rt
        self.turns.step(lines, (float(nose[0]), float(nose[2])), (float(fw[0]), float(fw[1])), v, cars.uid,
                        where[:, 0], where[:, 1], cars.heading + math.atan2(fw[0], fw[1]), cars.half_len,
                        np.hypot(cars.speed, cars.cross), dt)

    def step(self, telemetry: TelemetrySnapshot, manual: DriverCommand) -> DriverCommand:
        command = super().step(telemetry, manual)
        if not self.enabled:
            return command
        dt = max(self.dt or 0.1, 1e-6)
        self.lead = self.leads.find(self._env, telemetry, dt)
        self._avoid_users = self.leads.users
        decision = self._keep_clear(telemetry, dt)
        if decision.joining is not None and (self.lead is None or decision.joining[0] < self.lead.distance):
            # Someone moving over into the car's path: followed from now, not from when they are in it.
            distance, speed, kind = decision.joining
            self.lead = Lead(distance, speed, telemetry.state.v_ego - speed, kind)
        self._pass(telemetry, dt)
        home = self.passer.home_lead
        if home is not None and (self.lead is None or home[0] < self.lead.distance):
            # Out passing and coming back: what is in the lane it is coming back to.
            distance, speed, kind = home
            self.lead = Lead(distance, speed, telemetry.state.v_ego - speed, kind)
        if manual.throttle > self.pedal_deadband or manual.brake > self.pedal_deadband:
            # The driver has the pedals; start afresh when they let go.
            self.speed.reset()
            return command
        follow = None
        if self.lead is not None:
            follow = follow_accel(self.lead, telemetry.state.v_ego, self.leads.gains)
        if decision.cap is not None:
            follow = decision.cap if follow is None else min(follow, decision.cap)
        throttle, brake = self.speed.step(telemetry, getattr(self._env, "car", None), dt, follow)
        self.following = follow is not None and follow <= self.speed.last_request + 1e-6
        return DriverCommand(steer=command.steer, throttle=throttle, brake=brake)

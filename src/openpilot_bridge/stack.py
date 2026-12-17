"""The whole of openpilot driving the simulated car, as it drives a real one.

Where :mod:`.controller` runs only openpilot's neural network, this starts
openpilot itself (its manager, model, planner, controllers, state machine and
screen) and makes the simulator the car and the comma device around it:

    simulator                               openpilot
    ---------                               ---------
    two cameras, 20 frames a second   ->    modeld, the screen
    accelerometer, gyroscope, GPS     ->    locationd, calibration
    Toyota Corolla CAN messages       ->    card (the car interface)
    the Corolla's radar, also on CAN  ->    radard (the car ahead)
    steering torque, acceleration     <-    CAN messages for the car

openpilot is told it is in a 2020 Toyota Corolla (the simulator's default
car) and talks Toyota CAN to it.  What comes back is what a Corolla gets: a
torque for the power steering and an acceleration for the engine and brakes.
The simulator then plays those two parts of the car: a power-steering model
turns the torque into a wheel angle, and a pedal model turns the acceleration
into throttle and brake.

    stack = OpenpilotStack()                       # starts openpilot
    controller = OpenpilotStackController(stack)
    env.attach_controller(controller); controller.enable()
    controller.press_cruise()                      # engage / disengage

openpilot runs in real time, so the simulator must too.  Needs the full
openpilot build in ``~/apps/openpilot`` (see the README).
"""

from __future__ import annotations

import atexit
import math
import os
import shutil
import signal
import subprocess
import tempfile
from multiprocessing.connection import Listener
from pathlib import Path
from typing import Optional

import numpy as np

from src.controllers.controller import BaseController
from src.controllers.longitudinal import PedalModel
from src.sim.control_api import DriverCommand, TelemetrySnapshot
from src.sim.blindspot import blind_spot
from src.sim.device import CameraSpec, Device, DeviceConfig
from src.sim.ranging import Radar

WORKER = Path(__file__).with_name("stack_worker.py")
MODELD = Path(__file__).with_name("stack_modeld.py")
UI = Path(__file__).with_name("stack_ui.py")
PREFIX = "spinout"           # keeps this openpilot's files apart from any other
CAR = "TOYOTA_COROLLA_TSS2"
# openpilot's numbers for that car (opendbc: toyota/values.py, torque_data).
STEER_RATIO = 13.9           # steering wheel angle per road wheel angle
STEER_TORQUE_MAX = 1500.0    # full steering torque command
LAT_ACCEL_PER_TORQUE = 1.99  # sideways acceleration full torque holds [m/s^2]
EPS_SCALE = 0.73             # the steering's torque reading against the command
# The comma device's cameras (common/transformations/camera.py): 1928 x 1208
# with focal lengths of 2648 and 567 pixels.
ROAD_CAMERA = CameraSpec(1928, 1208, math.degrees(2.0 * math.atan(964.0 / 2648.0)))
WIDE_CAMERA = CameraSpec(1928, 1208, math.degrees(2.0 * math.atan(964.0 / 567.0)))
_GRAVITY = 9.81
_MPH = 0.44704
# Processes of openpilot with nothing to do here, or started here instead of by its manager.
BLOCKED = "ui,modeld,camerad,loggerd,encoderd,micd,logmessaged,manage_athenad,uploader,deleter,soundd,webrtcd,stream_encoderd"


class OpenpilotStack:
    """A running openpilot and the link to the simulated hardware around it."""

    def __init__(self, openpilot_dir: Optional[str] = None, log_dir: str = "debug/openpilot",
                 screen: bool = True, turn_on_signal: bool = True) -> None:
        """``screen=False`` leaves openpilot's own window closed.

        ``turn_on_signal`` adds the one thing here that openpilot does not do
        by itself: with the turn signal on below 20 mph, its model is asked to
        turn that way (see stack_modeld.py).  Without it the signal only
        changes lanes, as in a real car.
        """
        self.dir = Path(openpilot_dir or os.environ.get("OPENPILOT_DIR", "~/apps/openpilot")).expanduser()
        python = self.dir / ".venv" / "bin" / "python"
        if not (self.dir / "openpilot" / "cereal" / "messaging").exists() or not python.exists():
            raise FileNotFoundError(f"no built openpilot at {self.dir}")
        env = dict(os.environ)
        env.update({
            "OPENPILOT_PREFIX": PREFIX, "PASSIVE": "0", "NOBOARD": "1", "SIMULATION": "1", "SKIP_FW_QUERY": "1",
            "FINGERPRINT": CAR, "BLOCK": BLOCKED, "PYTHONPATH": str(self.dir),
            "PATH": f"{python.parent}:{env.get('PATH', '')}", "SPINOUT_TURN_ON_SIGNAL": str(int(turn_on_signal)),
        })
        env.pop("SDL_VIDEODRIVER", None)
        os.makedirs(f"/dev/shm/msgq_{PREFIX}", exist_ok=True)
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        self.log_path = Path(log_dir) / "manager.log"
        self._log = open(self.log_path, "w")
        # As tools/sim/launch_openpilot.sh: accept the terms and mark the device
        # calibrated, then run openpilot's manager, which starts the rest.
        manager = ("from openpilot.selfdrive.test.helpers import set_params_enabled; set_params_enabled();"
                   "import runpy; runpy.run_path('manager.py', run_name='__main__')")
        self._manager = subprocess.Popen([str(python), "-c", manager], env=env, cwd=self.dir / "openpilot/system/manager",
                                         stdout=self._log, stderr=subprocess.STDOUT, start_new_session=True)
        # openpilot's model process, on a faster engine than its PC default (see stack_modeld.py).
        self._modeld = subprocess.Popen([str(python), str(MODELD), str(self.dir)], env=env, cwd=self.dir,
                                        stdout=self._log, stderr=subprocess.STDOUT)
        # Its screen, in a window that leaves the keyboard to the simulator (see stack_ui.py).
        self._ui = subprocess.Popen([str(python), str(UI), str(self.dir)], env=env, cwd=self.dir,
                                    stdout=self._log, stderr=subprocess.STDOUT) if screen else None
        self._tmp = tempfile.mkdtemp(prefix="spinout-openpilot-")
        address = os.path.join(self._tmp, "hardware.sock")
        self._listener = Listener(address, family="AF_UNIX")
        self._listener._listener._socket.setblocking(False)     # the simulator never waits for openpilot
        self._worker = subprocess.Popen([str(python), str(WORKER), str(self.dir), address], env=env,
                                        stdout=self._log, stderr=subprocess.STDOUT)
        self._connection = None
        self._closed = False
        self.status: dict = {}
        atexit.register(self.close)

    @property
    def connected(self) -> bool:
        """Whether the simulated hardware is up (a second or two after starting)."""
        if self._connection is None and not self._closed:
            try:
                self._connection = self._listener.accept()
            except BlockingIOError:
                return False
            self._listener.close()
        return self._connection is not None

    def send_state(self, state: dict) -> None:
        if self.connected:
            self._connection.send({"state": state})

    def send_frames(self, road: np.ndarray, wide: np.ndarray) -> None:
        if self.connected:
            self._connection.send({"frames": (road, wide)})

    def poll(self) -> dict:
        """What openpilot is commanding and saying, as of its latest answer."""
        while self.connected and self._connection.poll():
            status = self._connection.recv()
            if "ready" not in status:
                self.status = status
        return self.status

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._connection is not None:
            try:
                self._connection.send(None)
            except (OSError, ValueError):
                pass
            self._connection.close()
            self._connection = None
        else:
            self._listener.close()
        ours = [p for p in (self._worker, self._modeld, self._ui) if p is not None]
        for process in ours:
            process.terminate()
        try:
            os.killpg(self._manager.pid, signal.SIGINT)      # the manager stops everything it started
        except ProcessLookupError:
            pass
        for process in (*ours, self._manager):
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
        self._log.close()
        shutil.rmtree(self._tmp, ignore_errors=True)

    def __del__(self) -> None:
        if hasattr(self, "_closed"):
            self.close()


class OpenpilotStackController(BaseController):
    """The simulated Corolla's side of openpilot: its sensors, steering and pedals.

    It stays attached and enabled for as long as the car's ignition is on, so
    that openpilot always sees the car; while openpilot is not engaged the
    driver's own steering and pedals pass straight through.

      set_speed: cruise speed handed to openpilot when engaging [m/s]
      follow_route: do what a driver following directions would ahead of the
        turns on the simulator's route: put the turn signal on and turn the
        cruise speed down to ``turn_speed``.  openpilot is told nothing else
        about the route
      signal_distance, signal_seconds: how far ahead of a turn to signal, the
        greater of the two [m, s]
      camera_scale: size of the camera pictures drawn, as a share of
        1928 x 1208 (one over a whole number); openpilot gets them enlarged
        to full size
      radar: play the car's radar from what stands ahead in the world
        (see src/sim/ranging.py); without it the radar reports an empty road
    """

    def __init__(self, stack: OpenpilotStack, *, set_speed: float = 45.0 * _MPH, camera_scale: float = 0.5,
                 steer_response: float = 0.15, follow_route: bool = False, signal_distance: float = 30.0,
                 signal_seconds: float = 4.0, turn_speed: float = 15.0 * _MPH, radar: bool = True) -> None:
        super().__init__("openpilot", control_rate_hz=1000.0)      # on every step of the simulator
        self.stack = stack
        self.set_speed = set_speed
        self.camera_scale = camera_scale
        self.steer_response = steer_response      # seconds for the steering to settle on a torque
        self.follow_route = follow_route
        self.signal_distance, self.signal_seconds, self.turn_speed = signal_distance, signal_seconds, turn_speed
        self._signalled = None        # the route's turn the signal was last put on for
        self.cruise_active = False
        self._wanted = False          # cruise asked for before openpilot was ready
        self.device: Optional[Device] = None
        self._override: Optional[bool] = None
        self.status: dict = {}
        self._wheel = 0.0             # road-wheel angle the power steering holds [rad], left positive
        self._last_wheel = 0.0
        self._trim = 0.0
        self._pedals: Optional[PedalModel] = None
        self._time = 0.0              # simulator time of the last step
        self._frames_time = -1.0      # and of the last camera pictures
        self.use_radar = radar
        self.radar: Optional[Radar] = None
        self._radar_time = -1.0       # and of the last radar scan
        self._radar_tracks: list = []
        self._was_active = False
        self._alert = ""
        self._standby: Optional[BaseController] = None      # who drives until openpilot first takes over
        self._standby_command: Optional[DriverCommand] = None
        self._standby_time = 0.0

    @property
    def controls_speed(self) -> bool:
        """Whether the simulator's speed plan is being followed: only by the driver standing in."""
        return self._standby is not None

    # -- who drives while openpilot starts -----------------------------------

    def stand_in(self, driver: BaseController) -> None:
        """Let ``driver`` drive until openpilot engages, or the person steers or brakes.

        openpilot takes a quarter of a minute to start, and the car may be moving.
        """
        driver.attach(self._env)
        driver.enable()
        driver.reset()
        self._standby, self._standby_command = driver, None
        self.preview_rate_hz = driver.preview_rate_hz

    def _stand_down(self) -> None:
        if self._standby is not None:
            self._standby.detach()
            self._standby = self._standby_command = None
            self.preview_rate_hz = None

    def _stand_in_command(self, telemetry: TelemetrySnapshot, manual: DriverCommand, now: float) -> DriverCommand:
        """The stand-in driver's command, worked out as often as it asks to be."""
        period = 1.0 / max(self._standby.control_rate_hz, 1e-3)
        if self._standby_command is None or not 0.0 <= now - self._standby_time < period - 1e-9:
            self._standby_time = now
            self._standby_command = self._standby.step(telemetry, manual)
        return self._standby_command

    # -- lifecycle -----------------------------------------------------------

    def on_attach(self) -> None:
        self.device = Device(self._env, DeviceConfig(steer_ratio=STEER_RATIO))
        # The driver's steering reaches openpilot as torque on the wheel
        # rather than switching this controller off.
        if self._override is None:
            self._override = self._env.manual_override
        self._env.manual_override = False
        self._pedals = None
        self.radar = Radar(self._env) if self.use_radar and getattr(self._env, "render_ctx", None) else None
        self._radar_tracks = []

    def on_detach(self) -> None:
        self._stand_down()
        self.cruise_active = self._wanted = False
        if self._override is not None:
            self._env.manual_override = self._override
            self._override = None

    def reset(self) -> None:
        self._trim = 0.0
        self._time = 0.0
        self._frames_time = -1.0
        self._radar_time = -1.0
        if self._standby is not None:
            self._standby.reset()
            self._standby_command = None

    def press_cruise(self) -> bool:
        """The cruise control button: engage openpilot, or disengage it.

        openpilot takes a quarter of a minute to start; pressed before then,
        it engages as soon as it is ready.  Returns whether it is now wanted on.
        """
        if self.cruise_active or self._wanted:
            self.cruise_active = self._wanted = False
            self._stand_down()
        elif self.status.get("engageable"):
            self.cruise_active = True
        else:
            self._wanted = True
            print("openpilot is starting; it will engage when ready")
        return self.cruise_active or self._wanted

    def _drive_route(self, speed: float) -> float:
        """What a driver following the route does for openpilot ahead of a turn:
        puts the turn signal on and turns the cruise speed down.  Returns the
        cruise speed to set [m/s]."""
        route = getattr(getattr(self._env, "world", None), "route", None)
        projection = self._env._planner._last_projection
        if route is None or projection is None:
            return self.set_speed
        s = float(projection[0])
        turns = [m for m in route.maneuvers if m["kind"] in ("left", "right")]
        if self._signalled is not None and s - self._signalled["s"] > 20.0:
            if self._env.turn_signal == self._signalled["kind"]:      # the turn was not made; give up on it
                self._env.set_turn_signal("")
            self._signalled = None
        for turn in turns:
            ahead = turn["s"] - s
            if 0.0 < ahead < max(self.signal_distance, self.signal_seconds * speed) and turn is not self._signalled:
                self._signalled = turn
                self._env.set_turn_signal(turn["kind"])
            # Slow in good time: openpilot only turns below 20 mph.
            if -10.0 < ahead < self.signal_distance + max(speed ** 2 - self.turn_speed ** 2, 0.0) / (2.0 * 1.0):
                return min(self.set_speed, self.turn_speed)
        return self.set_speed

    # -- the car's own parts -------------------------------------------------

    def _power_steering(self, torque: float, speed: float, dt: float) -> float:
        """Road-wheel angle after ``dt`` of the given steering torque (-1..1, left positive).

        A torque holds a sideways acceleration (as openpilot's torque
        controller assumes), so the wheel turns until the car is cornering
        that hard.
        """
        v = max(abs(speed), 4.0)
        wheelbase = float(self._env.car.wheelbase_m)
        holding = v * v * math.tan(self._wheel) / wheelbase
        rate = (torque * LAT_ACCEL_PER_TORQUE - holding) * wheelbase / (v * v * self.steer_response)
        self._wheel += float(np.clip(rate, -0.6, 0.6)) * dt
        limit = float(self._env.car.max_steer_angle)
        self._wheel = float(np.clip(self._wheel, -limit, limit))
        return self._wheel

    def _pedal_command(self, accel: float, telemetry: TelemetrySnapshot, dt: float) -> tuple[float, float]:
        """Throttle and brake that give the acceleration openpilot asks of the car."""
        state = telemetry.state
        if self._pedals is None:
            self._pedals = PedalModel.from_car(self._env.car)
        if abs(state.v_ego) < 0.1 and accel <= 0.0:
            self._trim = 0.0
            return 0.0, 0.3           # held at a standstill
        self._trim = float(np.clip(self._trim + 2.0 * (accel - state.long_accel) * dt, -2.0, 2.0))
        need = accel + self._trim + self._pedals.resistance(state.v_ego) + _GRAVITY * math.sin(state.pitch)
        if need >= 0.0:
            return float(np.clip(need / self._pedals.accel_at_full_throttle(state.v_ego), 0.0, 1.0)), 0.0
        return 0.0, float(np.clip(-need / self._pedals.brake_decel, 0.0, 1.0))

    # -- every step of the simulator -----------------------------------------

    def step(self, telemetry: TelemetrySnapshot, manual: DriverCommand) -> DriverCommand:
        status = self.status = self.stack.poll()
        state = telemetry.state
        now = float(self._env.time)
        dt = float(np.clip(now - self._time, 1e-3, 0.05))
        self._time = now
        gas, brake = manual.throttle > 0.02, manual.brake > 0.02
        # The car's cruise control drops out on the brake, or when openpilot asks.
        if brake or (self.cruise_active and status.get("cancel_request")):
            self.cruise_active = self._wanted = False
        elif self._wanted and status.get("engageable"):
            self.cruise_active, self._wanted = True, False
        active = self.cruise_active and bool(status.get("active"))
        if active or brake or abs(manual.steer) > 0.02:
            self._stand_down()
        set_speed = self._drive_route(float(state.v_ego)) if self.follow_route and active else self.set_speed
        self._report(status, active)

        steering = active and bool(status.get("steer_request"))
        torque = float(status.get("torque_cmd", 0.0)) / STEER_TORQUE_MAX if steering else 0.0
        if steering:
            wheel = self._power_steering(torque, state.v_ego, dt)
            steer = self.device.command(0.0, math.degrees(wheel) * STEER_RATIO).steer + manual.steer
        else:
            self._wheel = float(state.steering_angle)
            steer = manual.steer
        if active and not gas:
            throttle, brake_out = self._pedal_command(float(status.get("accel_cmd", 0.0)), telemetry, dt)
        else:
            self._trim = 0.0
            throttle, brake_out = manual.throttle, manual.brake
        if self._standby is not None:
            command = self._stand_in_command(telemetry, manual, now)
            steer, throttle, brake_out = command.steer, command.throttle, command.brake

        if self.radar is not None and not 0.0 <= now - self._radar_time < self.radar.period - 1e-6:
            self._radar_time = now
            # One entry per radar track, in its slot; uid 0 marks an empty one.
            self._radar_tracks = [(t.uid if t.valid else 0, float(t.long_dist), float(t.lat_dist), float(t.rel_speed))
                                  for t in self.radar.read().tracks]
        frame = self.device.read(images=False, labels=False)
        wheel_deg = math.degrees(state.steering_angle) * STEER_RATIO
        north = float(frame.position[2])
        self.stack.send_state({
            "speed": max(float(state.v_ego), 0.0), "long_accel": float(state.long_accel),
            "steering_wheel_deg": wheel_deg,
            "steering_wheel_rate_deg": (wheel_deg - self._last_wheel) / dt,
            "eps_torque": torque * STEER_TORQUE_MAX / EPS_SCALE,
            "driver_torque": float(np.clip(manual.steer * 600.0, -600.0, 600.0)),
            "steer_active": steering, "gas_pressed": gas, "brake_pressed": brake,
            "cruise_main": True, "cruise_active": self.cruise_active, "set_speed": set_speed, "blinker": self._env.turn_signal,
            "accelerometer": [float(a) for a in frame.accelerometer],
            "gyroscope": [float(g) for g in frame.gyroscope],
            "position_ne": [north, float(frame.position[0])], "altitude": float(frame.position[1]),
            "bearing_deg": float(frame.bearing_deg),
            "radar_tracks": self._radar_tracks,
            "blindspot": tuple(blind_spot(self._env)),
        })
        self._last_wheel = wheel_deg
        if not 0.0 <= now - self._frames_time < 0.05 - 1e-6:      # the cameras take 20 pictures a second
            self._frames_time = now
            self.stack.send_frames(self.device.image(ROAD_CAMERA.scaled(self.camera_scale)),
                                   self.device.image(WIDE_CAMERA.scaled(self.camera_scale)))
        return DriverCommand(steer=steer, throttle=throttle, brake=brake_out)

    def _report(self, status: dict, active: bool) -> None:
        """Say when openpilot takes or gives up the car, and what it tells the driver."""
        if active != self._was_active:
            print(f"openpilot {'ENGAGED' if active else 'disengaged'}")
            self._was_active = active
        alert = status.get("alert", "")
        if alert != self._alert:
            if alert:
                print(f"openpilot: {alert}")
            self._alert = alert


__all__ = ["OpenpilotStack", "OpenpilotStackController", "ROAD_CAMERA", "WIDE_CAMERA"]

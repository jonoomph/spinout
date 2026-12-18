"""What a comma-style driving device on the windscreen would see and feel.

One call gives everything such a device records at an instant, and the
labels a driving model is trained to predict from it::

    device = Device(env)
    frame = device.read()

    frame.road_image       # (1208, 1928, 3) uint8 RGB, 40 degree camera
    frame.wide_image       # same size, 120 degree camera
    frame.accelerometer    # m/s^2, device frame
    frame.gyroscope        # rad/s, device frame
    frame.velocity         # m/s, device frame
    frame.position         # world x, y, z of the device
    frame.bearing_deg      # compass heading
    frame.speed            # m/s
    frame.steering_angle_deg
    frame.plan_path        # where the planner means to take the car, next 10 s
    frame.axes             # device orientation in the world (forward, right, up)
    frame.intent           # what the route does next, one-hot over INTENTS (a model input)
    frame.intent_distance  # metres until it begins, 0 while under way
    frame.blindspot        # the car's blind-spot monitor: (left, right), as openpilot gets it
    frame.speed_limit      # m/s, the posted limit here (a model input)
    frame.expert_curvature, frame.expert_accel, frame.expert_should_stop
                           # what the built-in driver just asked of the car, while it drives
    frame.lane_lines       # painted lines of the lane, next 192 m
    frame.road_edges       # edges of the pavement, next 192 m
    frame.radar, frame.lidar   # with Device(env, radar=True, lidar=True); see ranging.py

Everything spatial is in the **device frame**: x forward, y to the right,
z down, origin at the device, in metres.  That is the frame openpilot uses
for the same quantities.

Pictures need the renderer (an ``Environment`` in ``mode="eval"`` after
``env.init_renderer()``); ``read(images=False)``
gives the rest without one.

The label a driving model learns its path from is where the car **really**
went, which a frame cannot know when it is read.  :class:`DriveLog` keeps the
frames of a drive and fills in ``path`` and ``path_speed`` afterwards from the
poses the device actually reached.  ``Device.apply(accel, steering_angle_deg)``
turns the two numbers openpilot commands into the simulator's pedals and
steering.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from contextlib import nullcontext
from dataclasses import dataclass, field
import math
from typing import Optional, Tuple

import numpy as np

from .blindspot import blind_spot
from .carmodel import car_model
from .control_api import DriverCommand
from .roads.route import INTENT_REACH, INTENTS

# The times and distances at which openpilot's driving model reports its
# path and lane lines: 33 points, bunched up close.
PLAN_POINTS = 33
T_IDXS = 10.0 * (np.arange(PLAN_POINTS) / (PLAN_POINTS - 1)) ** 2    # s ahead
X_IDXS = 192.0 * (np.arange(PLAN_POINTS) / (PLAN_POINTS - 1)) ** 2   # m ahead


@dataclass(frozen=True)
class CameraSpec:
    """A camera: picture size [px] and horizontal field of view [deg]."""

    width: int = 1928
    height: int = 1208
    fov_deg: float = 40.0

    @property
    def focal_px(self) -> float:
        return 0.5 * self.width / math.tan(math.radians(self.fov_deg) / 2.0)

    @property
    def intrinsics(self) -> np.ndarray:
        """Pinhole camera matrix for pixel coordinates (x right, y down)."""
        f = self.focal_px
        return np.array([[f, 0.0, 0.5 * self.width], [0.0, f, 0.5 * self.height], [0.0, 0.0, 1.0]])

    def scaled(self, scale: float) -> "CameraSpec":
        return CameraSpec(max(2, int(round(self.width * scale))), max(2, int(round(self.height * scale))), self.fov_deg)


@dataclass(frozen=True)
class DeviceConfig:
    """Where the device sits and what it carries.

      mount_height: height of the device above the road [m], and
      mount_forward: how far ahead of the car's centre of gravity it sits [m].
        Left out, it sits where it would in this car: at the top centre of
        the windscreen, behind the glass (see ``carmodel.py``)
      road_camera / wide_camera: the two forward cameras
      steer_ratio: steering-wheel angle per road-wheel angle
      accel_to_throttle / decel_to_brake: acceleration [m/s^2] that full
        throttle and full brake stand for when applying a commanded acceleration
    """

    mount_height: Optional[float] = None
    mount_forward: Optional[float] = None
    road_camera: CameraSpec = CameraSpec(fov_deg=40.0)
    wide_camera: CameraSpec = CameraSpec(fov_deg=120.0)
    steer_ratio: float = 15.0
    accel_to_throttle: float = 1.6
    decel_to_brake: float = 4.0


@dataclass
class DeviceFrame:
    """Everything the device records at one instant.  See the module docstring."""

    time: float = 0.0
    road_image: Optional[np.ndarray] = None
    wide_image: Optional[np.ndarray] = None
    accelerometer: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -9.81]))
    gyroscope: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    bearing_deg: float = 0.0
    speed: float = 0.0
    steering_angle_deg: float = 0.0
    # Rows: the device's forward, right and up directions in world x, y, z.
    axes: np.ndarray = field(default_factory=lambda: np.eye(3))
    # Route intent, an input as a navigation instruction is to a driver: what
    # the route does next (one-hot over ``INTENTS``: none, turn left/right,
    # lane change left/right, keep left/right for an exit or merge) and how
    # far ahead it begins [m] (0 while under way, NaN for none).  The camera
    # cannot show which way a route goes, so a model needs to be told.
    intent: np.ndarray = field(default_factory=lambda: np.eye(len(INTENTS))[0])
    intent_distance: float = float("nan")
    # The car's blind-spot monitor (see blindspot.py): someone beside or
    # coming up in the lane (left, right).  A model input, as the mirror
    # lights are to a driver.
    blindspot: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=bool))
    # The posted limit where the car is [m/s]; NaN off any route.  A model
    # input, as a car reads it off its map or its sign camera.
    speed_limit: float = float("nan")
    # Labels: what the built-in driver asked of the car in the step that
    # ended at this frame, as openpilot's model says the same things.
    # ``expert_curvature`` [1/m, right positive] is the path its steering
    # asks for, ``expert_accel`` [m/s^2] the acceleration it wants, and
    # ``expert_should_stop`` whether it is holding the car still on the
    # brake (the acceleration it wants is then 0).  ``expert_command`` is
    # the steer, throttle and brake that came of them.  NaN (and False)
    # while it is not the one driving.
    expert_curvature: float = float("nan")
    expert_accel: float = float("nan")
    expert_should_stop: bool = False
    expert_command: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    # Labels.  ``path`` is (33, 3): where the device really was at each of
    # ``T_IDXS`` seconds from now, in this frame's device frame, and
    # ``path_speed`` its speed then.  Only a :class:`DriveLog` can know them;
    # a frame read live has NaN.  ``plan_path`` and ``plan_speed`` are what
    # the built-in planner meant to do at the same times (its route and speed
    # plan, without slowing for traffic it follows).
    # ``lane_lines`` is (4, 33, 2): the sideways and downward position (y, z)
    # of the left-far, left-near, right-near and right-far line at each of
    # ``X_IDXS`` metres ahead.  ``road_edges`` is (2, 33, 2): left and right.
    # NaN where there is no line (across a junction) or the road has ended.
    path: np.ndarray = field(default_factory=lambda: np.full((PLAN_POINTS, 3), np.nan))
    path_speed: np.ndarray = field(default_factory=lambda: np.full(PLAN_POINTS, np.nan))
    plan_path: np.ndarray = field(default_factory=lambda: np.full((PLAN_POINTS, 3), np.nan))
    plan_speed: np.ndarray = field(default_factory=lambda: np.full(PLAN_POINTS, np.nan))
    lane_lines: np.ndarray = field(default_factory=lambda: np.full((4, PLAN_POINTS, 2), np.nan))
    road_edges: np.ndarray = field(default_factory=lambda: np.full((2, PLAN_POINTS, 2), np.nan))
    # A ``RadarScan`` and a ``LidarScan`` (see ranging.py), where the device has them.
    radar: Optional[object] = None
    lidar: Optional[object] = None

    def arrays(self) -> dict:
        """The frame's numbers as plain arrays (no pictures), ready to save."""
        ranging = {}
        if self.radar is not None:
            ranging["radar_tracks"] = self.radar.array()
        if self.lidar is not None:
            ranging["lidar_ranges"] = self.lidar.ranges
        return {
            **ranging,
            "time": np.float64(self.time),
            "accelerometer": np.asarray(self.accelerometer, dtype=np.float32),
            "gyroscope": np.asarray(self.gyroscope, dtype=np.float32),
            "velocity": np.asarray(self.velocity, dtype=np.float32),
            "position": np.asarray(self.position, dtype=np.float64),
            "bearing_deg": np.float32(self.bearing_deg),
            "speed": np.float32(self.speed),
            "steering_angle_deg": np.float32(self.steering_angle_deg),
            "axes": np.asarray(self.axes, dtype=np.float64),
            "intent": np.asarray(self.intent, dtype=np.float32),
            "intent_distance": np.float32(self.intent_distance),
            "blindspot": np.asarray(self.blindspot, dtype=bool),
            "speed_limit": np.float32(self.speed_limit),
            "expert_curvature": np.float32(self.expert_curvature),
            "expert_accel": np.float32(self.expert_accel),
            "expert_should_stop": np.bool_(self.expert_should_stop),
            "expert_command": np.asarray(self.expert_command, dtype=np.float32),
            "path": np.asarray(self.path, dtype=np.float32),
            "path_speed": np.asarray(self.path_speed, dtype=np.float32),
            "plan_path": np.asarray(self.plan_path, dtype=np.float32),
            "plan_speed": np.asarray(self.plan_speed, dtype=np.float32),
            "lane_lines": np.asarray(self.lane_lines, dtype=np.float32),
            "road_edges": np.asarray(self.road_edges, dtype=np.float32),
        }


def to_device_frame(points: np.ndarray, origin: np.ndarray, forward: np.ndarray, right: np.ndarray,
                    up: np.ndarray) -> np.ndarray:
    """World points ``(..., 3)`` as (forward, right, down) of a device at ``origin``."""
    rel = np.asarray(points, dtype=float) - np.asarray(origin, dtype=float)
    return np.stack([rel @ forward, rel @ right, -(rel @ up)], axis=-1)


def sample_ahead(points: np.ndarray, at: np.ndarray = X_IDXS) -> np.ndarray:
    """Read a line off at set distances ahead.

    ``points`` is ``(n, 3)`` in the device frame, in order along the road, and
    ``at`` goes up.
    Returns ``(len(at), 2)``: the line's (y, z) where it crosses each distance
    ahead, NaN where it does not reach, has a gap, or has turned back.
    """
    out = np.full((len(at), 2), np.nan)
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        return out
    solid = np.isfinite(points).all(axis=1).tolist()
    rows, wanted = points.tolist(), np.asarray(at, dtype=float).tolist()
    found = [None] * len(wanted)
    for i in range(len(rows) - 1):
        if not (solid[i] and solid[i + 1]):
            continue
        x0, y0, z0 = rows[i]
        x1, y1, z1 = rows[i + 1]
        if x1 <= x0:
            # A line curling back on itself is behind whatever came before.
            if x1 < x0 - 1.0:
                break
            continue
        for k in range(bisect_left(wanted, x0), bisect_right(wanted, x1)):
            if found[k] is None:
                t = (wanted[k] - x0) / (x1 - x0)
                found[k] = out[k] = (y0 + (y1 - y0) * t, z0 + (z1 - z0) * t)
    return out


class Device:
    """A comma-style device fixed in the car of an :class:`Environment`."""

    def __init__(self, env, config: Optional[DeviceConfig] = None, radar=None, lidar=None) -> None:
        """``radar`` and ``lidar`` add those to what the device reads: ``True``
        for the usual one, or a ``RadarConfig`` / ``LidarConfig``."""
        self.env = env
        self.config = config or DeviceConfig()
        self.radar = self.lidar = None
        if radar or lidar:
            from .ranging import Lidar, LidarConfig, Radar, RadarConfig

            if radar:
                self.radar = Radar(env, radar if isinstance(radar, RadarConfig) else None)
            if lidar:
                self.lidar = Lidar(env, lidar if isinstance(lidar, LidarConfig) else None)

    # -- where the device is ---------------------------------------------

    def pose(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``(position, forward, right, up)`` of the device in the world."""
        body = self.env.car.body
        forward = body.rot.rotate(np.array([0.0, 0.0, 1.0]))
        right = body.rot.rotate(np.array([1.0, 0.0, 0.0]))
        up = body.rot.rotate(np.array([0.0, 1.0, 0.0]))
        mount = self._mount()
        position = np.asarray(body.pos, dtype=float) + up * mount[1] + forward * mount[2]
        return position, forward, right, up

    def _mount(self) -> np.ndarray:
        """Where the device sits in the car's own frame (x right, y up, z forward)."""
        car, cfg = self.env.car, self.config
        mount = np.array(car_model(car).mounts["camera"], dtype=float)
        if cfg.mount_height is not None:
            mount[1] = cfg.mount_height - float(car.cg_height_m)
        if cfg.mount_forward is not None:
            mount[2] = cfg.mount_forward
        return mount

    @property
    def mount_height(self) -> float:
        """Height of the device above the road with the car at rest [m]."""
        return float(self._mount()[1] + self.env.car.cg_height_m)

    # -- reading ---------------------------------------------------------

    def read(self, images: bool = True, labels: bool = True, image_scale: float = 1.0,
             ranging: bool = True) -> DeviceFrame:
        """Everything at this instant.

        ``image_scale`` shrinks the pictures (0.25 gives 482 x 302) for
        recording a lot of driving cheaply; the cameras' view is unchanged.
        ``ranging`` reads the radar and the lidar, where the device has them.
        """
        env = self.env
        state = env._telemetry.state
        position, forward, right, up = self.pose()
        velocity = np.asarray(env.car.body.vel, dtype=float)
        frame = DeviceFrame(
            time=float(env.time),
            accelerometer=np.asarray(state.accelerometer, dtype=float),
            gyroscope=np.asarray(state.gyroscope, dtype=float),
            velocity=np.array([velocity @ forward, velocity @ right, -(velocity @ up)]),
            position=position,
            bearing_deg=math.degrees(math.atan2(forward[0], forward[2])) % 360.0,
            speed=float(np.linalg.norm(velocity)),
            steering_angle_deg=math.degrees(state.steering_angle) * self.config.steer_ratio,
            axes=np.stack([forward, right, up]),
        )
        if images:
            shadows = getattr(getattr(env, "render_ctx", None), "sun_shadows", None)
            with shadows.held() if shadows is not None else nullcontext():
                frame.road_image = self.image(self.config.road_camera.scaled(image_scale))
                frame.wide_image = self.image(self.config.wide_camera.scaled(image_scale))
        if ranging and self.radar is not None:
            frame.radar = self.radar.read()
        if ranging and self.lidar is not None:
            frame.lidar = self.lidar.read()
        frame.intent, frame.intent_distance = self.route_intent()
        seen = blind_spot(self.env)
        frame.blindspot = np.array([seen.left, seen.right])
        frame.speed_limit = self.speed_limit()
        self._expert(frame)
        if labels:
            frame.plan_path, frame.plan_speed = self.future_path()
            frame.lane_lines, frame.road_edges = self.lane_lines()
        return frame

    def image(self, camera: CameraSpec) -> np.ndarray:
        """Picture from one of the device's cameras, ``(height, width, 3)`` uint8 RGB."""
        position, forward, right, up = self.pose()
        return self.env.render_camera(position, forward, right, up, (camera.width, camera.height), camera.fov_deg)

    def route_intent(self) -> Tuple[np.ndarray, float]:
        """What the route does next, one-hot over ``INTENTS``, and metres to it."""
        onehot = np.zeros(len(INTENTS))
        route = getattr(getattr(self.env, "world", None), "route", None)
        projection = self.env._planner._last_projection
        if route is None or projection is None:
            onehot[0] = 1.0
            return onehot, float("nan")
        s = float(projection[0])
        name, distance = route.intent_at(s)
        # A lane change to pass (or back after) counts as one, whichever comes first.
        move = getattr(self.env._planner, "lane_move", None)
        change = move.changing(s, reach=INTENT_REACH) if move is not None else None
        if change is not None and (name == "none" or change[1] < distance):
            name, distance = "lane_change_" + change[0], change[1]
        onehot[INTENTS.index(name)] = 1.0
        return onehot, distance

    def speed_limit(self) -> float:
        """The posted limit where the car is [m/s]; NaN where there is none."""
        planner = self.env._planner
        projection = planner._last_projection
        if projection is None or not planner.speed_limits:
            return float("nan")
        return float(planner._speed_limit_at(float(projection[0])))

    # -- labels ----------------------------------------------------------

    def curvature_of(self, steer: float) -> float:
        """The path curvature [1/m, right positive] a steer command asks for at this speed.

        The other way round from :meth:`command`: the wheel angle that share
        of the steering is, and the circle a car of this wheelbase then drives.
        """
        car = self.env.car
        wheel = float(steer) * self._steer_available()      # road-wheel angle, left positive
        return -math.tan(wheel) / float(car.wheelbase_m)

    def _steer_available(self) -> float:
        """The road-wheel angle full steering gives at this speed [rad]: less, the faster."""
        car = self.env.car
        speed = abs(float(np.dot(car.body.vel, car.body.rot.rotate(np.array([0.0, 0.0, 1.0])))))
        return float(car.max_steer_angle) / (1.0 + speed / max(float(car.speed_steer_scale), 1e-6))

    def _expert(self, frame: DeviceFrame) -> None:
        """Fill in what the built-in driver asked for, if it is the one driving."""
        env = self.env
        command = getattr(env, "_controller_last_command", None)
        controller = getattr(env, "_controller", None)
        pedals = getattr(controller, "speed", None)
        if command is None or not getattr(controller, "expert", False):
            return
        if not getattr(env, "_controller_following_last_step", False):
            return
        frame.expert_command = np.array([command.steer, command.throttle, command.brake], dtype=float)
        frame.expert_curvature = self.curvature_of(command.steer)
        if pedals is not None and hasattr(pedals, "last_request"):
            frame.expert_accel = float(pedals.last_request)
            frame.expert_should_stop = bool(getattr(pedals, "standing", False))


    def future_path(self) -> Tuple[np.ndarray, np.ndarray]:
        """Where the plan would take the device over the next 10 s.

        Returns ``(path, speed)``: ``path[k]`` is the device's position
        ``T_IDXS[k]`` seconds from now, in today's device frame, following the
        driving line at the planned speeds; ``speed[k]`` is the speed then.
        """
        env = self.env
        path = np.full((PLAN_POINTS, 3), np.nan)
        speed = np.full(PLAN_POINTS, np.nan)
        planner = env._planner
        route = getattr(getattr(env, "world", None), "route", None)
        projection = planner._last_projection
        profile = planner.speed.profile
        if projection is None or planner.s.size < 2 or profile.empty:
            return path, speed
        s_now = float(projection[0])
        t_now = profile.time_at(planner.speed.plan_station(s_now))
        s_then, v_then, _ = profile.sample_time(t_now + T_IDXS)
        s_then = np.maximum(s_then, s_now)
        line = np.array([planner._line_point(float(s))[:2] for s in s_then])
        position, forward, right, up = self.pose()
        if route is not None:
            height = np.interp(s_then, route.s, route.height)
        else:
            height = np.full(PLAN_POINTS, position[1] - self.mount_height)
        # The device rides at its mounting height above the road all the way.
        world = np.column_stack([line[:, 0], height + self.mount_height, line[:, 1]])
        path = to_device_frame(world, position, forward, right, up)
        return path, np.asarray(v_then, dtype=float)

    def lane_lines(self) -> Tuple[np.ndarray, np.ndarray]:
        """Painted lines and pavement edges ahead, at ``X_IDXS`` metres.

        Returns ``(lane_lines, road_edges)`` shaped ``(4, 33, 2)`` and
        ``(2, 33, 2)``: (y, z) in the device frame of the left-far, left-near,
        right-near and right-far line of the lane the route is in, and of the
        left and right edge of the pavement.
        """
        lines = np.full((4, PLAN_POINTS, 2), np.nan)
        edges = np.full((2, PLAN_POINTS, 2), np.nan)
        route = getattr(getattr(self.env, "world", None), "route", None)
        if route is None or len(route.lines) < 2:
            return lines, edges
        position, forward, right, up = self.pose()
        # The stretch of route from just behind the device to as far as is asked.
        flat = np.hypot(route.points[:, 0] - position[0], route.points[:, 1] - position[2])
        projection = self.env._planner._last_projection
        if projection is not None:
            # Look only near where the car is known to be: a route can pass
            # the same spot twice.
            flat = np.where(np.abs(route.s - projection[0]) < 60.0, flat, np.inf)
        if not np.isfinite(flat).any():
            return lines, edges
        here = int(np.argmin(flat))
        first = max(here - 3, 0)
        last = int(np.searchsorted(route.s, route.s[here] + X_IDXS[-1] + 30.0))
        for k in range(4):
            lines[k] = sample_ahead(to_device_frame(route.lines[first:last, k], position, forward, right, up))
        for k in range(2):
            edges[k] = sample_ahead(to_device_frame(route.edges[first:last, k], position, forward, right, up))
        return lines, edges

    # -- commands --------------------------------------------------------

    def command(self, accel: float, steering_angle_deg: float) -> DriverCommand:
        """The simulator's pedals and steering for an openpilot-style command.

        ``accel`` is the wanted acceleration [m/s^2] and ``steering_angle_deg``
        the wanted steering-wheel angle (positive to the left).
        """
        cfg = self.config
        # The car allows less wheel angle the faster it goes; ask for the
        # share of what is available now.
        available = self._steer_available()
        wheel = math.radians(steering_angle_deg) / cfg.steer_ratio
        return DriverCommand(
            steer=float(np.clip(wheel / max(available, 1e-6), -1.0, 1.0)),
            throttle=float(np.clip(accel / cfg.accel_to_throttle, 0.0, 1.0)),
            brake=float(np.clip(-accel / cfg.decel_to_brake, 0.0, 1.0)),
        )


def driven_path(time: np.ndarray, position: np.ndarray, axes: np.ndarray,
                speed: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Label each instant of a drive with where the device really went.

    ``time`` (n,), ``position`` (n, 3), ``axes`` (n, 3, 3) and ``speed`` (n,)
    are the device's pose at each recorded instant.  Returns ``(path,
    path_speed)`` shaped ``(n, 33, 3)`` and ``(n, 33)``: for instant ``i``,
    where the device was ``T_IDXS`` seconds later, in instant ``i``'s device
    frame, and how fast it was going.  NaN past the end of the recording.
    """
    time = np.asarray(time, dtype=float)
    position = np.asarray(position, dtype=float)
    axes = np.asarray(axes, dtype=float)
    speed = np.asarray(speed, dtype=float)
    n = len(time)
    path = np.full((n, PLAN_POINTS, 3), np.nan)
    path_speed = np.full((n, PLAN_POINTS), np.nan)
    if n == 0:
        return path, path_speed
    for i in range(n):
        when = time[i] + T_IDXS
        ok = when <= time[-1] + 1e-9
        if not ok.any():
            continue
        at = when[ok]
        world = np.column_stack([np.interp(at, time, position[:, k]) for k in range(3)])
        forward, right, up = axes[i]
        path[i, ok] = to_device_frame(world, position[i], forward, right, up)
        path_speed[i, ok] = np.interp(at, time, speed)
    return path, path_speed


class DriveLog:
    """The frames of one drive, labelled with where the car went once it is over.

        log = DriveLog()
        for ...:
            env.step(...)
            log.add(device.read(images=False).arrays())
        rows = log.arrays()          # every key stacked; path and path_speed filled in

    The labels at the end of a drive reach less far ahead (NaN past the last
    frame), so the last 10 s are best left out of training or masked.
    """

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, row: dict) -> None:
        """One frame, as ``DeviceFrame.arrays()`` gives it."""
        self.rows.append(row)

    def __len__(self) -> int:
        return len(self.rows)

    def arrays(self) -> dict:
        if not self.rows:
            return {}
        out = {key: np.stack([row[key] for row in self.rows]) for key in self.rows[0]}
        path, speed = driven_path(out["time"], out["position"], out["axes"], out["speed"])
        out["path"] = path.astype(np.float32)
        out["path_speed"] = speed.astype(np.float32)
        return out


__all__ = [
    "CameraSpec",
    "Device",
    "DeviceConfig",
    "DeviceFrame",
    "DriveLog",
    "INTENTS",
    "driven_path",
    "PLAN_POINTS",
    "T_IDXS",
    "X_IDXS",
    "sample_ahead",
    "to_device_frame",
]

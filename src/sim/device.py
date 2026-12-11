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
    frame.path             # where the car is going, next 10 s
    frame.lane_lines       # painted lines of the lane, next 192 m
    frame.road_edges       # edges of the pavement, next 192 m
    frame.radar, frame.lidar   # with Device(env, radar=True, lidar=True); see ranging.py

Everything spatial is in the **device frame**: x forward, y to the right,
z down, origin at the device, in metres.  That is the frame openpilot uses
for the same quantities.

Pictures need the renderer (an ``Environment`` in ``mode="eval"`` after
``env.init_renderer()``); ``read(images=False)``
gives the rest without one.  ``Device.apply(accel, steering_angle_deg)``
turns the two numbers openpilot commands into the simulator's pedals and
steering.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional, Tuple

import numpy as np

from .carmodel import car_model
from .control_api import DriverCommand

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
    # Labels.  ``path`` is (33, 3): the device's planned position at each of
    # ``T_IDXS`` seconds from now; ``path_speed`` the planned speed then.
    # ``lane_lines`` is (4, 33, 2): the sideways and downward position (y, z)
    # of the left-far, left-near, right-near and right-far line at each of
    # ``X_IDXS`` metres ahead.  ``road_edges`` is (2, 33, 2): left and right.
    # NaN where there is no line (across a junction) or the road has ended.
    path: np.ndarray = field(default_factory=lambda: np.full((PLAN_POINTS, 3), np.nan))
    path_speed: np.ndarray = field(default_factory=lambda: np.full(PLAN_POINTS, np.nan))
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
            "path": np.asarray(self.path, dtype=np.float32),
            "path_speed": np.asarray(self.path_speed, dtype=np.float32),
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

    ``points`` is ``(n, 3)`` in the device frame, in order along the road.
    Returns ``(len(at), 2)``: the line's (y, z) where it crosses each distance
    ahead, NaN where it does not reach, has a gap, or has turned back.
    """
    out = np.full((len(at), 2), np.nan)
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        return out
    x = points[:, 0]
    solid = np.isfinite(points).all(axis=1)
    for i in range(len(points) - 1):
        if not (solid[i] and solid[i + 1]):
            continue
        x0, x1 = x[i], x[i + 1]
        if x1 <= x0:
            # A line curling back on itself is behind whatever came before.
            if x1 < x0 - 1.0:
                break
            continue
        hit = (at >= x0) & (at <= x1) & np.isnan(out[:, 0])
        if hit.any():
            t = ((at[hit] - x0) / (x1 - x0))[:, None]
            out[hit] = points[i, 1:] + (points[i + 1, 1:] - points[i, 1:]) * t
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
        )
        if images:
            frame.road_image = self.image(self.config.road_camera.scaled(image_scale))
            frame.wide_image = self.image(self.config.wide_camera.scaled(image_scale))
        if ranging and self.radar is not None:
            frame.radar = self.radar.read()
        if ranging and self.lidar is not None:
            frame.lidar = self.lidar.read()
        if labels:
            frame.path, frame.path_speed = self.future_path()
            frame.lane_lines, frame.road_edges = self.lane_lines()
        return frame

    def image(self, camera: CameraSpec) -> np.ndarray:
        """Picture from one of the device's cameras, ``(height, width, 3)`` uint8 RGB."""
        position, forward, right, up = self.pose()
        return self.env.render_camera(position, forward, right, up, (camera.width, camera.height), camera.fov_deg)

    # -- labels ----------------------------------------------------------

    def future_path(self) -> Tuple[np.ndarray, np.ndarray]:
        """Where the plan takes the device over the next 10 s.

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
        car = self.env.car
        speed = abs(float(np.dot(car.body.vel, car.body.rot.rotate(np.array([0.0, 0.0, 1.0])))))
        # The car allows less wheel angle the faster it goes; ask for the
        # share of what is available now.
        available = float(car.max_steer_angle) / (1.0 + speed / max(float(car.speed_steer_scale), 1e-6))
        wheel = math.radians(steering_angle_deg) / cfg.steer_ratio
        return DriverCommand(
            steer=float(np.clip(wheel / max(available, 1e-6), -1.0, 1.0)),
            throttle=float(np.clip(accel / cfg.accel_to_throttle, 0.0, 1.0)),
            brake=float(np.clip(-accel / cfg.decel_to_brake, 0.0, 1.0)),
        )


__all__ = [
    "CameraSpec",
    "Device",
    "DeviceConfig",
    "DeviceFrame",
    "PLAN_POINTS",
    "T_IDXS",
    "X_IDXS",
    "sample_ahead",
    "to_device_frame",
]

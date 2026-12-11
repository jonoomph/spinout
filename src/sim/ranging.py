"""Radar and lidar: how far away the world is, measured from the car.

    radar = Radar(env)                 # on the front edge of the hood
    scan = radar.read()
    scan.tracks                        # up to 16 objects ahead, as a car's radar reports them
    scan.points                        # the single returns behind them

    lidar = Lidar(env)                 # on the centre of the roof
    scan = lidar.read()
    scan.ranges                        # (16, 360) metres, NaN where nothing came back
    scan.points()                      # (n, 3) the same as points around the car

Both look at the same world the cameras do: the graphics card draws it once
more from the sensor, writing distance in place of colour, into a picture only
a few dozen pixels high.  That is far cheaper than a camera picture (see
``tools/sensor_bench.py``), and like the cameras it needs the renderer (an
``Environment`` in ``mode="eval"`` after ``init_renderer()``).

Everything spatial is in the frame of ``device.py``: x forward, y to the
right, z down, in metres, with the origin at the sensor.

What they see is what stands in the world: buildings, bridges, trees, lamps,
cones, signs and signals.  The radar ignores the road and the ground, and
anything it meets at a glancing angle, as a real one gets little back from
them.  There is no other traffic in the simulator yet, so nothing it reports
is moving.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .carmodel import mount_pose

# What a return came off.
GROUND, STRUCTURE, BUILDING, SIGN = 0, 1, 2, 3
KIND_NAMES = ("ground", "structure", "building", "sign")

_VERTEX = """
#version 330
in vec3 in_vert;
in float in_kind;
uniform mat4 mvp;
out vec3 v_pos;
flat out float v_kind;
void main() {
    gl_Position = mvp * vec4(in_vert, 1.0);
    v_pos = in_vert;
    v_kind = in_kind;
}
"""

# Distance, the surface's normal (turned to face the sensor), and what it is.
_FRAGMENT = """
#version 330
in vec3 v_pos;
flat in float v_kind;
uniform vec3 origin;
out vec4 hit;
void main() {
    vec3 ray = v_pos - origin;
    vec3 n = normalize(cross(dFdx(v_pos), dFdy(v_pos)));
    if (dot(n, ray) > 0.0) n = -n;
    hit = vec4(length(ray), n.x, n.y, v_kind + (n.z < 0.0 ? 16.0 : 0.0));
}
"""


class RangeRenderer:
    """Draws the world as distances from a point.  One is shared per environment."""

    def __init__(self, env) -> None:
        if getattr(env, "render_ctx", None) is None:
            raise RuntimeError("radar and lidar need the renderer: call init_renderer() first")
        self.env = env
        self.ctx = env.render_ctx.ctx
        self.program = self.ctx.program(vertex_shader=_VERTEX, fragment_shader=_FRAGMENT)
        self._built_for = None
        self._vbo = self._vao = None
        self._targets: dict = {}
        self.vertex_count = 0

    @classmethod
    def of(cls, env) -> "RangeRenderer":
        mine = env.__dict__.get("_range_renderer")
        if mine is None or mine.ctx is not env.render_ctx.ctx:
            mine = env.__dict__["_range_renderer"] = cls(env)
        return mine

    # -- the world as bare triangles ------------------------------------------

    def world_vertices(self) -> np.ndarray:
        """Everything solid in the world: ``(n, 4)`` x y z and kind."""
        env = self.env
        parts: List[Tuple[np.ndarray, int]] = [(np.asarray(env.t_vertices).reshape(-1, 7)[:, :3], GROUND)]
        world = getattr(env, "world", None)
        if world is not None:
            road = world.road_vertices()
            # The road's potholes and paint are a few centimetres of nothing at this scale.
            for name in ("deck", "skirt"):
                parts.append((road[name].reshape(-1, 7)[:, :3], GROUND))
            parts.append((road["structures"].reshape(-1, 10)[:, :3], STRUCTURE))
            furniture = world.furniture
            parts.append((np.asarray(furniture.posts).reshape(-1, 7)[:, :3], SIGN))
            parts.append((np.asarray(furniture.signal_static).reshape(-1, 10)[:, :3], SIGN))
            for sign in furniture.signs:
                parts.append((np.asarray(sign.verts).reshape(-1, 5)[:, :3], SIGN))
        buildings = getattr(env, "buildings", None)
        if buildings and buildings.get("vertices") is not None and len(buildings["vertices"]):
            parts.append((np.asarray(buildings["vertices"]).reshape(-1, 10)[:, :3], BUILDING))
        out = [np.hstack([p, np.full((len(p), 1), kind)]) for p, kind in parts if len(p)]
        return np.concatenate(out).astype("f4")

    def _ensure_world(self) -> None:
        key = self.env.t_vbo
        if key is self._built_for:
            return
        for item in (self._vao, self._vbo):
            if item is not None:
                item.release()
        data = self.world_vertices()
        self.vertex_count = len(data)
        self._vbo = self.ctx.buffer(data.tobytes())
        self._vao = self.ctx.vertex_array(self.program, [(self._vbo, "3f 1f", "in_vert", "in_kind")])
        self._built_for = key

    # -- drawing --------------------------------------------------------------

    def render(self, position, views, tan_h: float, tan_v: float, size: Tuple[int, int], far: float):
        """Distances seen from ``position`` in each of ``views``.

        ``views`` is a list of ``(forward, right, up)``; each is drawn
        ``size`` = (width, height) pixels, reaching ``tan_h`` and ``tan_v`` to
        either side of ``forward``.  Returns ``(ranges, normals, kinds,
        directions)`` shaped ``(views, height, width[, 3])``: metres along
        each pixel's ray (0 where there is nothing within ``far``), the unit
        normal of the surface met, its kind, and the rays' unit directions,
        all in the world's axes; row 0 is the lowest.
        """
        import moderngl

        self._ensure_world()
        width, height = int(size[0]), int(size[1])
        key = (width * len(views), height)
        if key not in self._targets:
            self._targets[key] = self.ctx.framebuffer(
                color_attachments=[self.ctx.texture(key, 4, dtype="f4")],
                depth_attachment=self.ctx.depth_renderbuffer(key),
            )
        target = self._targets[key]
        ctx, scene = self.ctx, self.env.render_ctx
        position = np.asarray(position, dtype=float)
        near = 0.2
        proj = np.zeros((4, 4))
        proj[0, 0], proj[1, 1] = 1.0 / tan_h, 1.0 / tan_v
        proj[2, 2], proj[2, 3], proj[3, 2] = -(far + near) / (far - near), -2.0 * far * near / (far - near), -1.0
        was_wire = ctx.wireframe
        try:
            target.use()
            ctx.wireframe = False
            ctx.disable(moderngl.BLEND)
            ctx.polygon_offset = (0.0, 0.0)
            target.viewport = (0, 0, key[0], key[1])
            target.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
            self.program["origin"].value = tuple(float(v) for v in position)
            for k, (forward, right, up) in enumerate(views):
                view = np.eye(4)
                view[0, :3], view[1, :3], view[2, :3] = right, up, -np.asarray(forward)
                view[:3, 3] = -view[:3, :3] @ position
                self.program["mvp"].write((proj @ view).astype("f4").T.tobytes())
                target.viewport = (k * width, 0, width, height)
                self._vao.render(moderngl.TRIANGLES)
            raw = np.frombuffer(target.read(components=4, dtype="f4", alignment=1), dtype="f4")
        finally:
            ctx.enable(moderngl.BLEND)
            ctx.wireframe = was_wire
            ctx.screen.use()
            ctx.viewport = (0, 0, scene.width, scene.height)
        raw = raw.reshape(height, len(views), width, 4).transpose(1, 0, 2, 3)
        ranges = raw[..., 0].astype(float)
        flag = raw[..., 3]
        back = flag >= 16.0
        kinds = (flag - 16.0 * back).astype(np.uint8)
        nx, ny = raw[..., 1].astype(float), raw[..., 2].astype(float)
        nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0)) * np.where(back, -1.0, 1.0)
        normals = np.stack([nx, ny, nz], axis=-1)
        u = ((np.arange(width) + 0.5) / width * 2.0 - 1.0) * tan_h
        v = ((np.arange(height) + 0.5) / height * 2.0 - 1.0) * tan_v
        directions = np.empty((len(views), height, width, 3))
        for k, (forward, right, up) in enumerate(views):
            d = (np.asarray(forward)[None, None, :] + u[None, :, None] * np.asarray(right)[None, None, :]
                 + v[:, None, None] * np.asarray(up)[None, None, :])
            directions[k] = d / np.linalg.norm(d, axis=-1, keepdims=True)
        ranges[ranges > far] = 0.0
        return ranges, normals, kinds, directions


def _fit(env, name: str) -> None:
    """Have the car drawn with this sensor on it."""
    fitted = getattr(env, "fitted_sensors", None)
    if fitted is not None:
        fitted.add(name)


# -- lidar -----------------------------------------------------------------------


@dataclass(frozen=True)
class LidarConfig:
    """A spinning lidar: ``channels`` beams fanned between ``elevation_deg``
    (down, up), each read at ``azimuths`` evenly spaced bearings right round
    the car, out to ``max_range`` metres, ``rate_hz`` times a second.

    The default is the size of a small 16-beam unit at a coarse one degree.
    ``range_noise`` is the standard deviation of the error added to each
    range [m]; none by default, so that a scan is exact.
    """

    channels: int = 16
    azimuths: int = 360
    elevation_deg: Tuple[float, float] = (-15.0, 15.0)
    max_range: float = 100.0
    rate_hz: float = 10.0
    range_noise: float = 0.0


@dataclass
class LidarScan:
    """One turn of the lidar.

    ``ranges[c, a]`` is the distance along beam ``c`` at bearing ``a`` (NaN
    where nothing came back) and ``kinds[c, a]`` what it met (see
    ``KIND_NAMES``).  ``elevation_deg[c]`` is positive upward;
    ``azimuth_deg[a]`` runs clockwise from straight ahead.
    """

    time: float
    ranges: np.ndarray
    kinds: np.ndarray
    azimuth_deg: np.ndarray
    elevation_deg: np.ndarray

    def points(self) -> np.ndarray:
        """The returns as ``(n, 3)`` points: forward, right, down of the lidar."""
        el = np.radians(self.elevation_deg)[:, None]
        az = np.radians(self.azimuth_deg)[None, :]
        r = self.ranges
        xyz = np.stack([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), -r * np.sin(el)], axis=-1)
        return xyz[np.isfinite(r)]


class Lidar:
    """A lidar on the roof of the car of an :class:`Environment`."""

    mount = "lidar"

    def __init__(self, env, config: Optional[LidarConfig] = None, seed: int = 0) -> None:
        self.env = env
        self.config = cfg = config or LidarConfig()
        self.period = 1.0 / cfg.rate_hz
        self._rng = np.random.default_rng(seed)
        _fit(env, self.mount)
        self.azimuth_deg = np.arange(cfg.azimuths) * (360.0 / cfg.azimuths)
        self.elevation_deg = np.linspace(cfg.elevation_deg[0], cfg.elevation_deg[1], cfg.channels)
        # The turn is drawn as four pictures, each a quarter of it; every beam
        # reads the pixel it passes through.
        steepest = max(abs(e) for e in cfg.elevation_deg)
        self._tan_h = 1.0
        self._tan_v = math.tan(math.radians(steepest)) * math.sqrt(2.0) * 1.05
        self._size = (int(math.ceil(cfg.azimuths / 4 * 1.3)), int(max(cfg.channels * 2, 16)))
        az = np.radians(self.azimuth_deg)
        self._face = np.round(az / (0.5 * math.pi)).astype(int) % 4
        local = az - self._face * (0.5 * math.pi)
        local = (local + math.pi) % (2.0 * math.pi) - math.pi
        el = np.radians(self.elevation_deg)
        u = np.tan(local)[None, :] / self._tan_h
        v = np.tan(el)[:, None] / np.cos(local)[None, :] / self._tan_v
        width, height = self._size
        self._col = np.clip(((u + 1.0) * 0.5 * width).astype(int), 0, width - 1) + np.zeros_like(v, dtype=int)
        self._row = np.clip(((v + 1.0) * 0.5 * height).astype(int), 0, height - 1)
        self._face = self._face[None, :] + np.zeros_like(self._row)
        # Each beam's direction in the lidar's own axes (forward, right, up).
        self._beam = np.stack([
            np.cos(el)[:, None] * np.cos(az)[None, :], np.cos(el)[:, None] * np.sin(az)[None, :],
            np.sin(el)[:, None] + np.zeros_like(az)[None, :],
        ], axis=-1)

    def pose(self):
        """``(position, forward, right, up)`` of the lidar in the world."""
        return mount_pose(self.env.car, self.mount)

    def read(self) -> LidarScan:
        cfg = self.config
        position, forward, right, up = self.pose()
        views = [(forward, right, up), (right, -forward, up), (-forward, -right, up), (-right, forward, up)]
        ranges, normals, kinds, directions = RangeRenderer.of(self.env).render(
            position, views, self._tan_h, self._tan_v, self._size, cfg.max_range)
        pick = (self._face, self._row, self._col)
        r, n, d = ranges[pick], normals[pick], directions[pick]
        beam = self._beam[..., 0:1] * forward + self._beam[..., 1:2] * right + self._beam[..., 2:3] * up
        # The pixel's ray is not quite the beam: slide the hit along the
        # surface it landed on to where the beam itself meets it.
        along_pixel, along_beam = (d * n).sum(axis=-1), (beam * n).sum(axis=-1)
        ratio = np.where(np.abs(along_beam) > 1e-3, along_pixel / np.where(along_beam == 0.0, 1.0, along_beam), 1.0)
        r = r * np.clip(ratio, 0.5, 2.0)
        if cfg.range_noise > 0.0:
            r = r + self._rng.normal(0.0, cfg.range_noise, r.shape)
        out = np.where((r > 0.0) & (r <= cfg.max_range), r, np.nan).astype("f4")
        return LidarScan(float(self.env.time), out, np.where(np.isfinite(out), kinds[pick], 0).astype(np.uint8),
                         self.azimuth_deg.copy(), self.elevation_deg.copy())


# -- radar -----------------------------------------------------------------------


@dataclass(frozen=True)
class RadarConfig:
    """A forward radar of the kind adaptive cruise control uses.

      fov_deg: width of its view [deg]; vertical_fov_deg: its height
      max_range: how far it sees [m]
      beams: (across, up) how finely the view is sampled
      tracks: how many objects it reports at once (a Toyota's reports 16)
      rate_hz: scans a second
      min_return: least share of a beam a surface must send straight back to
        be seen, 0..1: the cosine of the angle it is met at
      gate: (along, across) size of one object [m]; returns closer together
        than this are reported as one
    """

    fov_deg: float = 60.0
    vertical_fov_deg: float = 9.0
    max_range: float = 200.0
    beams: Tuple[int, int] = (120, 10)
    tracks: int = 16
    rate_hz: float = 20.0
    min_return: float = 0.3
    gate: Tuple[float, float] = (4.0, 1.5)


@dataclass
class RadarTrack:
    """One object as the radar reports it.

    ``long_dist`` is how far ahead of the radar it is and ``lat_dist`` how
    far to the right [m]; ``rel_speed`` how fast it is drawing away [m/s]
    (negative when closing).  ``new`` marks the first scan a slot holds a
    different object, and ``uid`` numbers the objects as they are found.
    """

    slot: int
    long_dist: float = 0.0
    lat_dist: float = 0.0
    rel_speed: float = 0.0
    valid: bool = False
    new: bool = False
    kind: int = 0
    missed: int = 0
    uid: int = 0


@dataclass
class RadarScan:
    """One scan: ``tracks`` (always ``config.tracks`` slots, some not valid)
    and ``points``, the returns behind them as ``(n, 4)`` forward, right,
    down of the radar and kind."""

    time: float
    tracks: List[RadarTrack]
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))

    def array(self) -> np.ndarray:
        """The tracks as ``(slots, 6)``: valid, long_dist, lat_dist, rel_speed, new, kind."""
        return np.array([[t.valid, t.long_dist, t.lat_dist, t.rel_speed, t.new, t.kind] for t in self.tracks],
                        dtype="f4")


class Radar:
    """A radar on the front edge of the hood of the car of an :class:`Environment`."""

    mount = "radar"

    def __init__(self, env, config: Optional[RadarConfig] = None) -> None:
        self.env = env
        self.config = cfg = config or RadarConfig()
        self.period = 1.0 / cfg.rate_hz
        _fit(env, self.mount)
        self._tracks = [RadarTrack(slot) for slot in range(cfg.tracks)]
        self._time: Optional[float] = None
        self._found = 0

    def pose(self):
        """``(position, forward, right, up)`` of the radar in the world."""
        return mount_pose(self.env.car, self.mount)

    def returns(self) -> np.ndarray:
        """Every return of one scan: ``(n, 4)`` forward, right, down, kind."""
        cfg = self.config
        position, forward, right, up = self.pose()
        tan_h = math.tan(math.radians(cfg.fov_deg) / 2.0)
        tan_v = math.tan(math.radians(cfg.vertical_fov_deg) / 2.0)
        ranges, normals, kinds, directions = RangeRenderer.of(self.env).render(
            position, [(forward, right, up)], tan_h, tan_v, cfg.beams, cfg.max_range)
        r, n, k, d = ranges[0], normals[0], kinds[0], directions[0]
        seen = (r > 0.0) & (k != GROUND) & (-(d * n).sum(axis=-1) >= cfg.min_return)
        hit = d[seen] * r[seen][:, None]
        return np.column_stack([hit @ forward, hit @ right, -(hit @ up), k[seen]])

    @staticmethod
    def cluster(points: np.ndarray, gate: Tuple[float, float]) -> np.ndarray:
        """Returns grouped into objects: ``(m, 3)`` long_dist, lat_dist, kind,
        nearest first.  Each object is reported at its nearest return."""
        objects: List[List[float]] = []
        for x, y, _, kind in points[np.argsort(points[:, 0])]:
            for obj in objects:
                if x - obj[0] < gate[0] and abs(y - obj[1]) < gate[1]:
                    break
            else:
                objects.append([float(x), float(y), float(kind)])
        return np.asarray(objects, dtype=float).reshape(-1, 3)

    def read(self) -> RadarScan:
        cfg = self.config
        now = float(self.env.time)
        if self._time is not None and now < self._time:      # the drive was started again
            self._tracks = [RadarTrack(slot) for slot in range(cfg.tracks)]
            self._time = None
        dt = cfg.rate_hz ** -1 if self._time is None else now - self._time
        self._time = now
        points = self.returns()
        objects = self.cluster(points, cfg.gate)
        _, forward, _, _ = self.pose()
        # Nothing out there moves, so everything closes at the car's own speed.
        rel_speed = -float(np.dot(self.env.car.body.vel, forward))
        # What matters most is what is nearest the car's own path.
        objects = objects[np.argsort(objects[:, 0] + 4.0 * np.abs(objects[:, 1]))] if len(objects) else objects
        free = list(range(len(objects)))
        for track in self._tracks:
            track.new = False
            if not track.valid:
                continue
            expected = track.long_dist + track.rel_speed * dt
            near = [i for i in free if abs(objects[i, 0] - expected) < cfg.gate[0]
                    and abs(objects[i, 1] - track.lat_dist) < cfg.gate[1]]
            if near:
                best = min(near, key=lambda i: abs(objects[i, 0] - expected) + abs(objects[i, 1] - track.lat_dist))
                free.remove(best)
                track.long_dist, track.lat_dist, track.kind = objects[best, 0], objects[best, 1], int(objects[best, 2])
                track.rel_speed, track.missed = rel_speed, 0
            else:
                # Hold an object lost for a scan or two where it should be by now.
                track.missed += 1
                track.long_dist = expected
                if track.missed > 2 or track.long_dist <= 0.0:
                    track.valid = False
        empty = [t for t in self._tracks if not t.valid]
        for i, track in zip(free[:cfg.tracks], empty):
            track.long_dist, track.lat_dist, track.kind = objects[i, 0], objects[i, 1], int(objects[i, 2])
            track.rel_speed, track.valid, track.new, track.missed = rel_speed, True, True, 0
            self._found += 1
            track.uid = self._found
        return RadarScan(now, [RadarTrack(**vars(t)) for t in self._tracks], points)


__all__ = [
    "GROUND", "STRUCTURE", "BUILDING", "SIGN", "KIND_NAMES", "Lidar", "LidarConfig", "LidarScan", "Radar",
    "RadarConfig", "RadarScan", "RadarTrack", "RangeRenderer",
]

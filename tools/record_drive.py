"""Record a drive as a comma-style device would: pictures, motion and labels.

    python -m tools.record_drive --world town --seed 2 --seconds 60 --out debug/drive

writes, at 20 frames a second:

    OUT/road/000000.jpg ...   road camera (40 degrees)
    OUT/wide/000000.jpg ...   wide camera (120 degrees)
    OUT/frames.npz            one row per frame: time, accelerometer, gyroscope,
                              velocity, position, axes, intent,
                              intent_distance, speed_limit, bearing_deg, speed,
                              steering_angle_deg, path, path_speed, plan_path,
                              plan_speed, lane_lines, road_edges, and the
                              driver's expert_curvature, expert_accel,
                              expert_should_stop, expert_command; with --radar
                              and --lidar also radar_tracks and lidar_ranges
    OUT/meta.json             camera matrices and the label grids

The car drives itself along the route, with the game's own time steps, as fast
as it computes, until it has parked at the end of it (or crashed, or stood
still for a minute, or ``--seconds`` are up): ``meta.json`` says which, as
``ended``.  It also holds ``fingerprint``: the same seed gives the same drive,
and the same fingerprint, every time.  ``tools.record_many`` records many
drives at once.  No window is opened.  ``path`` and
``path_speed`` are where the car really went over the next 10 s (filled in
once the drive is over, NaN past its end); ``plan_path`` and ``plan_speed``
are what the planner meant to do.  See
``src/sim/device.py`` for what each value means.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


PARKED_WITHIN = 5.0         # m of the route's end: standing there, the drive is over
PARKED_FOR = 1.0            # s
STUCK_FOR = 60.0            # s standing anywhere else (longer than any red light)
LONGEST = 900.0         # s, the longest drive when no length is given


def record(world: str | None, seed: int, seconds: float | None, out: Path, scale: float = 0.25, fps: float = 20.0,
           weather: str | None = None, quality: int = 90, radar: bool = False, lidar: bool = False) -> dict:
    """Drive and record; returns what ``meta.json`` says.  ``world`` None is whatever the seed gives."""
    os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame
    from PIL import Image

    from src.controllers.pid import PIDDriveController
    from src.game import DEFAULT_GAME_ENV_CFG
    from src.sim.device import Device, DriveLog, INTENTS, T_IDXS, X_IDXS
    from src.sim.environment import Environment

    pygame.init()
    # The renderer needs a window to belong to; nothing is drawn in it (``skip_render``), and
    # the drive is not paced against the clock.
    pygame.display.set_mode((320, 200), pygame.OPENGL | pygame.DOUBLEBUF)
    cfg = {**DEFAULT_GAME_ENV_CFG, "seed": seed, "realtime": False}
    if world:
        cfg["world"] = world
    if weather:
        cfg["weather"] = weather
    env = Environment(cfg, mode="eval")
    env.reset(seed=seed)
    env.init_renderer()
    env.skip_render = True
    controller = PIDDriveController()
    controller.attach(env)
    env.attach_controller(controller)
    controller.enable()
    device = Device(env, radar=radar, lidar=lidar)

    out = Path(out)
    (out / "road").mkdir(parents=True, exist_ok=True)
    (out / "wide").mkdir(parents=True, exist_ok=True)
    log = DriveLog()
    period = 1.0 / fps
    seen = hashlib.sha256()
    limit, still, ended = LONGEST if seconds is None else seconds, 0.0, "time"
    while env.time < limit:
        _, _, terminated, truncated, info = env.step(None, [])
        body = env.car.body
        for moving in (body.pos, body.vel, body.rot.arr, body.angvel):
            seen.update(np.asarray(moving, dtype=float).tobytes())
        if env.time + 1e-9 >= len(log) * period:
            frame = device.read(image_scale=scale)
            name = f"{len(log):06d}.jpg"
            Image.fromarray(frame.road_image).save(out / "road" / name, quality=quality)
            Image.fromarray(frame.wide_image).save(out / "wide" / name, quality=quality)
            seen.update(frame.road_image.tobytes())
            seen.update(frame.wide_image.tobytes())
            log.add(frame.arrays())
        if terminated or truncated:
            ended = info["reason"]
            break
        still = still + env.dt if float(np.linalg.norm(body.vel)) < 0.2 else 0.0
        if still >= PARKED_FOR:
            projection = env._planner._last_projection
            if projection is not None and env.world.route.length - float(projection[0]) < PARKED_WITHIN:
                ended = "arrived"
                break
            if still >= STUCK_FOR:
                ended = "stuck"
                break
    np.savez_compressed(out / "frames.npz", **log.arrays())
    road, wide = device.config.road_camera.scaled(scale), device.config.wide_camera.scaled(scale)
    meta = {
        "world": env.world.network.template, "seed": seed, "fps": fps, "frames": len(log),
        "seconds": round(float(env.time), 3), "ended": ended, "fingerprint": seen.hexdigest(),
        "precipitation": env.precipitation,
        "frame": "x forward, y right, z down, metres, origin at the device",
        "mount_height_m": device.mount_height,
        "steer_ratio": device.config.steer_ratio,
        "road_camera": {"width": road.width, "height": road.height, "fov_deg": road.fov_deg,
                        "intrinsics": road.intrinsics.tolist()},
        "wide_camera": {"width": wide.width, "height": wide.height, "fov_deg": wide.fov_deg,
                        "intrinsics": wide.intrinsics.tolist()},
        "path_seconds_ahead": T_IDXS.tolist(),
        "path": "where the device really was T s later (NaN past the end of the drive)",
        "plan_path": "where the planner meant the device to be T s later",
        "axes": "device forward, right, up as world x, y, z rows",
        "intent": list(INTENTS),
        "intent_distance": "metres until the intent begins, 0 while under way, NaN for none",
        "speed_limit": "the posted limit where the car is, m/s",
        "expert_curvature": "the path the driver's steering asked for, 1/m, right positive",
        "expert_accel": "the acceleration the driver wanted, m/s^2 (0 while expert_should_stop)",
        "expert_should_stop": "the driver was holding the car still on the brake",
        "expert_command": ["steer", "throttle", "brake"],
        "lines_metres_ahead": X_IDXS.tolist(),
        "lane_lines": ["left far", "left near", "right near", "right far"],
        "road_edges": ["left", "right"],
    }
    if device.radar is not None:
        meta["radar_tracks"] = ["valid", "long_dist", "lat_dist", "rel_speed", "new", "kind"]
    if device.lidar is not None:
        meta["lidar"] = {"azimuth_deg": device.lidar.azimuth_deg.tolist(),
                         "elevation_deg": device.lidar.elevation_deg.tolist(),
                         "max_range": device.lidar.config.max_range}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--world", default=None, help="crossroad, interchange, town or country (else by the seed)")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=None, help="stop after this long (else the whole route)")
    parser.add_argument("--out", type=Path, default=Path("debug/drive"))
    parser.add_argument("--scale", type=float, default=0.25, help="picture size as a share of 1928x1208")
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--weather", default=None)
    parser.add_argument("--radar", action="store_true", help="also record the radar's tracks")
    parser.add_argument("--lidar", action="store_true", help="also record the lidar's ranges")
    args = parser.parse_args()
    meta = record(args.world, args.seed, args.seconds, args.out, args.scale, args.fps, args.weather,
                  radar=args.radar, lidar=args.lidar)
    print(f"Wrote {meta['frames']} frames to {args.out} ({meta['ended']} after {meta['seconds']:.0f} s)")


if __name__ == "__main__":
    main()

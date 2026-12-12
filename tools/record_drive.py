"""Record a drive as a comma-style device would: pictures, motion and labels.

    python -m tools.record_drive --world town --seed 2 --seconds 60 --out debug/drive

writes, at 20 frames a second:

    OUT/road/000000.jpg ...   road camera (40 degrees)
    OUT/wide/000000.jpg ...   wide camera (120 degrees)
    OUT/frames.npz            one row per frame: time, accelerometer, gyroscope,
                              velocity, position, axes, intent,
                              intent_distance, bearing_deg, speed,
                              steering_angle_deg, path, path_speed, plan_path,
                              plan_speed, lane_lines, road_edges; with --radar
                              and --lidar also radar_tracks and lidar_ranges
    OUT/meta.json             camera matrices and the label grids

The car drives itself along the route.  No window is opened.  ``path`` and
``path_speed`` are where the car really went over the next 10 s (filled in
once the drive is over, NaN past its end); ``plan_path`` and ``plan_speed``
are what the planner meant to do.  See
``src/sim/device.py`` for what each value means.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


def record(world: str, seed: int, seconds: float, out: Path, scale: float = 0.25, fps: float = 20.0,
           weather: str | None = None, quality: int = 90, radar: bool = False, lidar: bool = False) -> int:
    """Drive and record; returns the number of frames written."""
    os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame
    from PIL import Image

    from src.controllers.pid import PIDDriveController
    from src.sim.device import Device, DriveLog, INTENTS, T_IDXS, X_IDXS
    from src.sim.environment import Environment

    pygame.init()
    # A small hidden window keeps the renderer (and the rain) running; it is
    # not paced against the clock, so the drive is recorded as fast as it goes.
    pygame.display.set_mode((320, 200), pygame.OPENGL | pygame.DOUBLEBUF)
    cfg = {"seed": seed, "world": world, "dt": 0.01, "substeps": 3, "realtime": False}
    if weather:
        cfg["weather"] = weather
    env = Environment(cfg, mode="eval")
    env.reset(seed=seed)
    env.init_renderer()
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
    while env.time < seconds:
        env.step(None, [])
        if env.time + 1e-9 < len(log) * period:
            continue
        frame = device.read(image_scale=scale)
        name = f"{len(log):06d}.jpg"
        Image.fromarray(frame.road_image).save(out / "road" / name, quality=quality)
        Image.fromarray(frame.wide_image).save(out / "wide" / name, quality=quality)
        log.add(frame.arrays())
    np.savez_compressed(out / "frames.npz", **log.arrays())
    road, wide = device.config.road_camera.scaled(scale), device.config.wide_camera.scaled(scale)
    meta = {
        "world": world, "seed": seed, "fps": fps, "frames": len(log),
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
    return len(log)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--world", default="town", help="crossroad, interchange, town or country")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--out", type=Path, default=Path("debug/drive"))
    parser.add_argument("--scale", type=float, default=0.25, help="picture size as a share of 1928x1208")
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--weather", default=None)
    parser.add_argument("--radar", action="store_true", help="also record the radar's tracks")
    parser.add_argument("--lidar", action="store_true", help="also record the lidar's ranges")
    args = parser.parse_args()
    frames = record(args.world, args.seed, args.seconds, args.out, args.scale, args.fps, args.weather,
                    radar=args.radar, lidar=args.lidar)
    print(f"Wrote {frames} frames to {args.out}")


if __name__ == "__main__":
    main()

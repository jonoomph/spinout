"""How much time the car's sensors cost.

    python -m tools.sensor_bench --world town

Times one reading of each camera, the radar, and the lidar at several sizes,
and says what share of real time each takes at its own rate (a share of 5%
means the sensor uses a twentieth of every second).  No window is opened.
"""

from __future__ import annotations

import argparse
import os
import time


def bench(world: str, seed: int, repeats: int = 60) -> list[tuple[str, float, float]]:
    """``(name, milliseconds a reading, readings a second)`` for each sensor."""
    os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame

    from src.controllers.pid import PIDDriveController
    from src.sim.device import CameraSpec, Device
    from src.sim.environment import Environment
    from src.sim.ranging import Lidar, LidarConfig, Radar, RadarConfig, RangeRenderer

    pygame.init()
    pygame.display.set_mode((320, 200), pygame.OPENGL | pygame.DOUBLEBUF)
    env = Environment({"seed": seed, "world": world, "weather": "dry", "dt": 0.01, "substeps": 3, "realtime": False},
                      mode="eval")
    env.reset(seed=seed)
    env.init_renderer()
    controller = PIDDriveController()
    controller.attach(env)
    env.attach_controller(controller)
    controller.enable()
    for _ in range(500):
        env.step(None, [])
    device = Device(env)
    half = CameraSpec().scaled(0.5)
    sensors = [
        ("road camera 964 x 604", lambda: device.image(half), 20.0),
        ("radar 120 x 10 beams", Radar(env).read, 20.0),
        ("radar 240 x 20 beams", Radar(env, RadarConfig(beams=(240, 20))).read, 20.0),
    ]
    for channels, azimuths in ((16, 360), (32, 720), (64, 1440), (128, 2048)):
        lidar = Lidar(env, LidarConfig(channels=channels, azimuths=azimuths))
        sensors.append((f"lidar {channels} x {azimuths} ({channels * azimuths:,} beams)", lidar.read, 10.0))
    rows = []
    for name, read, rate in sensors:
        read()
        env.render_ctx.ctx.finish()
        start = time.perf_counter()
        for _ in range(repeats):
            read()
        rows.append((name, (time.perf_counter() - start) / repeats * 1000.0, rate))
    print(f"{world}: {RangeRenderer.of(env).vertex_count // 3:,} triangles to range against")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--world", default="town")
    parser.add_argument("--seed", type=int, default=4)
    args = parser.parse_args()
    for name, ms, rate in bench(args.world, args.seed):
        print(f"  {name:36s} {ms:6.2f} ms   at {rate:.0f} Hz: {ms * rate / 10.0:5.1f}% of real time")


if __name__ == "__main__":
    main()

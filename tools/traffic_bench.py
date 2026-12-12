"""How much time traffic costs.

    python -m tools.traffic_bench --world town

Drives the same world with empty roads, some traffic and as much as it holds,
and times a whole frame of the game (physics at 300 Hz, traffic, drawing at
1280 x 720) and traffic's own share of it.  A frame has 16.7 ms at 60 frames
a second.  No window is opened.
"""

from __future__ import annotations

import argparse
import os
import time


def bench(world: str, seed: int, density: float, seconds: float = 20.0) -> dict:
    os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import numpy as np
    import pygame

    from src.controllers.pid import PIDDriveController
    from src.sim.environment import Environment

    pygame.init()
    pygame.display.set_mode((1280, 720), pygame.OPENGL | pygame.DOUBLEBUF)
    env = Environment({"seed": seed, "world": world, "weather": "dry", "render_fps": 60, "physics_hz": 300,
                       "realtime": False, "collisions": False, "traffic": {"density": density} if density else None},
                      mode="eval")
    env.reset(seed=seed)
    env.init_renderer()
    controller = PIDDriveController()
    controller.attach(env)
    env.attach_controller(controller)
    controller.enable()

    spent = {"traffic": 0.0, "draw": 0.0}

    def timed(name, method):
        def run(*args, **kwargs):
            start = time.perf_counter()
            try:
                return method(*args, **kwargs)
            finally:
                spent[name] += time.perf_counter() - start
        return run

    env._step_traffic = timed("traffic", env._step_traffic)
    env._draw_traffic = timed("draw", env._draw_traffic)
    for _ in range(90):
        env.step(None, [])
    env.render_ctx.ctx.finish()
    spent.update(traffic=0.0, draw=0.0)
    frames = []
    steps = int(seconds * 60)
    for _ in range(steps):
        start = time.perf_counter()
        env.step(None, [])
        frames.append(time.perf_counter() - start)
    env.render_ctx.ctx.finish()
    frames = np.array(frames) * 1000.0
    counts = env.traffic.summary() if env.traffic is not None else {"vehicles": 0, "people": 0}
    pygame.display.quit()
    return {
        "vehicles": counts["vehicles"], "people": counts["people"], "substeps": env.substeps,
        "frame": float(frames.mean()), "worst": float(np.percentile(frames, 99)),
        "traffic": spent["traffic"] / steps * 1000.0, "draw": spent["draw"] / steps * 1000.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--world", default="town", help="town, country, interchange or crossroad")
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=20.0)
    args = parser.parse_args()
    print(f"{'traffic':<10}{'vehicles':>9}{'people':>8}{'frame ms':>10}{'99% ms':>8}{'traffic ms':>12}{'drawing ms':>12}{'fps':>6}")
    for name, density in (("none", 0.0), ("some", 0.4), ("busiest", 1.0)):
        row = bench(args.world, args.seed, density, args.seconds)
        print(f"{name:<10}{row['vehicles']:>9}{row['people']:>8}{row['frame']:>10.1f}{row['worst']:>8.1f}"
              f"{row['traffic']:>12.2f}{row['draw']:>12.2f}{1000.0 / row['frame']:>6.0f}")
    print(f"physics steps per frame: {row['substeps']} (300 Hz at 60 frames a second)")


if __name__ == "__main__":
    main()

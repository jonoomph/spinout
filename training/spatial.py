"""Sample independent camera poses around an expert drive, without disturbing the car."""

import argparse
import math
from pathlib import Path

import numpy as np

from .plan import ROAD_DISTANCES
from .sim import Views, open_env, run_many
from .vision_check import paired_views

OUT = Path("training/runs/spatial")


def samples(seed):
    from src.controllers.pid import PIDDriveController
    from src.sim.device import Device

    env = open_env(seed, "country")
    driver = PIDDriveController()
    env.attach_controller(driver)
    driver.enable()
    device = Device(env)
    camera = Views(device).wide
    rng = np.random.default_rng(seed)
    images, labels = [], []
    for t in range(4, 28, 2):
        while env.time < t - 1e-8:
            _, _, end, trunc, _ = env.step(None, [])
            if end or trunc:
                return images, labels
        planner = env._planner
        s, left, heading = planner._last_projection
        if s + ROAD_DISTANCES[-1] >= planner.s[-1]:
            break
        curvature = planner._curvatures_at(s + ROAD_DISTANCES)
        position, forward, right, up = device.pose()
        normal = np.array([-math.cos(heading), 0., math.sin(heading)])
        angle = math.atan2(forward[0], forward[2])
        ground = env.terrain.get_height(position[0], position[2], y=position[1])
        # Independent signs prevent heading from identifying the side of the lane.
        for span, degrees in ((.35, 2), (.7, 4), (1., 6), (1.5, 10), (2.4, 15)):
            for sign in (-1, 1):
                offset = sign * rng.uniform(.45, 1.) * span
                yaw = math.radians(rng.uniform(-degrees, degrees))
                change = heading - yaw - angle
                c, sn = math.cos(change), math.sin(change)
                view = position + (offset - left) * normal
                view[1] += env.terrain.get_height(view[0], view[2], y=view[1]) - ground
                image = env.render_camera(view, forward*c + right*sn, right*c - forward*sn, up,
                                          (camera.width, camera.height), camera.fov_deg)
                images.append(image)
                labels.append([offset, yaw, *curvature])
    return images, labels


def collect(roads=36):
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = list(range(401, 437)) + list(range(445, 445 + roads - 36))
    batches = run_many(samples, [(seed,) for seed in seeds + list(range(437, 445))], 6)
    pairs = run_many(paired_views, [(seed,) for seed in range(301, 313)], 4)

    def stack(group):
        return tuple(np.concatenate([b[i] for b in group if b[0]]) for i in (0, 1))
    return stack(batches[:roads]), stack(batches[roads:]), np.concatenate([v["wide"] for pair in pairs for v in pair])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roads", type=int, choices=(36, 96), default=36)
    roads = parser.parse_args().roads
    data = collect(roads)
    from .spatial_fit import train
    train(*data, roads=roads)

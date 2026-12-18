"""Future supervision in device coordinates. Planner data never enters the policy."""

import numpy as np

from src.sim.device import T_IDXS, X_IDXS

# Time follows the car through turns. Boundaries stay visible even at a stop.
TIME_INDEX = np.round(np.linspace(0, 22, 13)).astype(int)
SECONDS = T_IDXS[TIME_INDEX]
METRES = X_IDXS[1:14]
# forward, right, speed, acceleration, heading, four lateral offsets and their validity
SCALE = np.array([40, 8, 20, 3, 1, 5, 5, 10, 10, 1, 1, 1, 1], dtype=np.float32)
SHAPE = (len(SECONDS), len(SCALE))
SIZE = int(np.prod(SHAPE))


def targets(device):
    path, speed = device.future_path()
    lines, edges = device.lane_lines()
    borders = np.concatenate((lines[1:3], edges))[:, 1:14, 0].T
    xy = path[TIME_INDEX, :2]
    velocity = np.gradient(xy, SECONDS, axis=0)
    heading = np.arctan2(velocity[:, 1], velocity[:, 0])
    heading[np.linalg.norm(velocity, axis=1) < .25] = np.nan
    v = speed[TIME_INDEX]
    return np.column_stack((xy, v, np.gradient(v, SECONDS), heading, borders,
                            np.isfinite(borders))).astype(np.float32)

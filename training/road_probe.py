"""Measure path and speed prediction on identical expert frames, before any learner drift."""
import json

import numpy as np

from . import pid_plan
from .pid_trial import world
from .road_scale import MODELS, OUT, RESERVED, TRAIN
from .score_pid import Oracle
from .sim import Views, _drive, run_many


def observations(seed):
    from src.sim.device import Device

    env = world(seed, "country")
    views = Views(Device(env))
    rows = []

    class Teacher(Oracle):
        def step(self, telemetry, manual):
            if env.time + 1e-9 >= self.next_capture:
                state = telemetry.state
                s = env._planner._last_projection[0]
                line = env._planner.driving_line_points(s, s + 31.)
                xy = np.asarray(line)[:, :2] - np.asarray(state.position)[[0, 2]]
                right = xy @ [np.cos(state.yaw), -np.sin(state.yaw)]
                truth = np.interp([10, 20, 30], np.arange(len(right)), right, right=np.nan)
                target = np.r_[truth, telemetry.future.speed[10] - state.v_ego]
                rows.append((*views(), pid_plan.sensors(state), target.astype("f")))
            return super().step(telemetry, manual)

    env.attach_controller(Teacher())
    env._controller.enable()
    _drive(env, 20, lambda: None)
    return tuple(np.stack(v) for v in zip(*rows))


def forecast(output):
    # Same integration as the preview, vectorized over the whole episode.
    k = output[:, 3::4] * pid_plan.SCALE[0]
    ds = np.diff(pid_plan.METRES)
    change = ds * (k[:, 1:] + k[:, :-1]) / 2
    mid = output[:, 1:2] / 10 - np.cumsum(change, axis=1) + change / 2
    right = output[:, :1] + np.cumsum(ds * np.sin(mid), axis=1)
    return np.column_stack((right[:, [4, 9, 14]], output[:, 4 + 10 * 4] * pid_plan.SCALE[1]))


def probe():
    import torch
    from .pid_fit import Camera, Planner, encode

    device = "cuda" if torch.cuda.is_available() else "cpu"
    camera = Camera().to(device).eval().requires_grad_(False)
    models = {}
    for name, path in MODELS.items():
        model = Planner(absolute_speed=True)
        model.load_state_dict(torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True))
        models[name] = model.to(device).eval().requires_grad_(False)
    results = {}
    for group, seeds in [("train", TRAIN), ("reserved", RESERVED)]:
        rows = run_many(observations, [(s,) for s in seeds], 4)
        episodes = encode(rows, camera, device)
        errors = {k: [] for k in ["straight_constant_speed", *models]}
        for maps, state, target in episodes:
            errors["straight_constant_speed"].append(target.numpy())
            for name, model in models.items():
                pred, _ = model(maps.to(device), state[None].to(device))
                errors[name].append(forecast(pred[0].cpu().numpy()) - target.numpy())
        results[group] = {k: np.nanmean(abs(np.concatenate(v)), axis=0).round(4).tolist()
                          for k, v in errors.items()}
        print(group, results[group], flush=True)
        (OUT / "probe.json").write_text(json.dumps(results, indent=2))
        del rows, episodes


if __name__ == "__main__":
    probe()

"""Counterfactual cameras on the same moving car. No changed physics or teacher commands."""
import argparse
import json

import numpy as np

from . import pid_plan
from .one_road import check_road
from .pid_trial import world
from .road_scale import TRAIN, RESERVED
from .score_pid import Oracle
from .signal_check import OUT, center_label
from .sim import Views, _drive, run_many

TRAINING = TRAIN[:5]
HOLDOUT = RESERVED[:5]
# Identical history, speed, suspension and lighting. Only camera position and yaw vary.
POSES = ((0., 0.), (.45, 0.), (-.45, 0.), (1., 0.), (-1., 0.),
         (0., 4.), (0., -4.), (1., -4.), (-1., 4.))
HORIZONS = np.array([0., 5., 10., 20., 30.])
EXTRA = ((2., 0.), (-2., 0.), (3.25, 0.), (-3.25, 0.), (0., 8.), (0., -8.))


def capture(seed, expanded=False, spread=False):
    from src.sim.device import Device

    env = world(seed, "country")
    check_road(env)
    planner = env._planner
    device = Device(env)
    rows = []

    class Shift:
        def image(self, spec):
            return env.render_camera(*self.pose, (spec.width, spec.height), spec.fov_deg)

    camera = Shift()
    views = Views(camera)
    history = []
    original = Views(device)

    class Reference(Oracle):
        def step(self, telemetry, manual):
            if expanded and not spread and env.time + 1e-9 >= self.next_capture:
                history.append((*original(), pid_plan.sensors(telemetry.state)))
            return super().step(telemetry, manual)

    env.attach_controller(Reference())
    env._controller.enable()
    for second in range(1, 21):
        if _drive(env, second * (2 if spread else 1), lambda: None)["ended"] != "time":
            raise ValueError("Incomplete reference")
        t = env._telemetry
        state = t.state
        pos, forward, right, up = device.pose()
        mount = pos - env.car.body.pos
        s = planner._last_projection[0]
        if s + max(HORIZONS) > planner.s[-1]:
            raise ValueError("Short route")
        points = np.stack([np.interp(s + HORIZONS, planner.s, v) for v in planner.positions.T], 1)
        for left, turn in (POSES + EXTRA if expanded else POSES):
            a = np.radians(turn)
            f = forward * np.cos(a) - right * np.sin(a)
            r = right * np.cos(a) + forward * np.sin(a)
            origin = env.car.body.pos - left * right
            camera.pose = (origin + mount + (f - forward) * (mount @ forward), f, r, up)
            yaw = np.arctan2(f[0], f[2])
            lateral = (points - origin[[0, 2]]) @ [np.cos(yaw), -np.sin(yaw)]
            heading = t.target.road_heading_error + state.yaw - yaw
            heading = np.arctan2(np.sin(heading), np.cos(heading))
            plan = center_label(t, planner)
            plan[0] += left
            plan[1] = 10 * heading
            rows.append((*views(), pid_plan.sensors(state), np.r_[lateral, np.degrees(heading), plan]))
    prefix = "expanded" if expanded else "views"
    if spread:
        prefix = "spread"
    elif expanded:
        assert len(history) == 200
        np.savez(OUT / f"history-{seed}.npz", *map(np.stack, zip(*history)))
    np.savez(OUT / f"{prefix}-{seed}.npz", *map(np.stack, zip(*rows)))
    print("Captured", seed, flush=True)


def geometry(plan):
    """Use the exact curvature integration from the preview at fixed stations."""
    k = plan[:, 3::4] * pid_plan.SCALE[0]
    change = np.diff(pid_plan.METRES) * (k[:, 1:] + k[:, :-1]) / 2
    mid = plan[:, 1:2] / 10 - np.cumsum(change, axis=1) + change / 2
    path = plan[:, :1] + np.cumsum(np.diff(pid_plan.METRES) * np.sin(mid), axis=1)
    return np.column_stack((plan[:, 0], path[:, 1:3].mean(1), path[:, [4, 9, 14]],
                            np.degrees(plan[:, 1] / 10)))


def metrics(pred, actual):
    diff = np.abs(pred - actual)
    groups = pred.reshape(-1, len(POSES), 6)
    return dict(mae=diff.mean(0).round(4).tolist(),
                centered=diff[::len(POSES)].mean(0).round(4).tolist(),
                response=[round(float(np.mean((groups[:, i, k] - groups[:, i+1, k]) / span)), 3)
                          for i, k, span in [(1, 0, .9), (3, 0, 2.), (5, 5, 8.)]])


def ridge(x, y):
    """Single linear readout. Match the penalty to the training feature scale."""
    import torch
    n = len(y)
    x = x.flatten(1).float()
    x -= x[:n].mean(0)
    gram = x @ x[:n].T
    gram /= gram[:n].diagonal().mean()
    labels = torch.as_tensor(y, dtype=x.dtype, device=x.device)
    w = torch.linalg.solve(gram[:n] + .05 * torch.eye(n, device=x.device), labels - labels.mean(0))
    return (gram[n:] @ w + labels.mean(0)).cpu().numpy()


def label_coverage():
    """Count actual targets, independent of how far the disturbed car moved."""
    import torch
    from .road_scale import OUT as BASE

    cache = torch.load(BASE / "features.pt", map_location="cpu", mmap=True, weights_only=True)
    plans = torch.cat([y for _, _, y in cache]).numpy()
    offset = np.abs(plans[:, 0])
    heading = np.degrees(np.abs(plans[:, 1]) / 10)
    return dict(samples=len(plans), offset_ge_45cm=int((offset >= .45).sum()),
                offset_ge_1m=int((offset >= 1.).sum()), heading_ge_4deg=int((heading >= 4.).sum()))


def run():
    import torch
    from torch.nn import functional as F
    from .pid_fit import Camera, Planner
    from .road_scale import OUT as BASE

    device = "cuda" if torch.cuda.is_available() else "cpu"
    camera = Camera().eval().requires_grad_(False).to(device)
    model = Planner(absolute_speed=True)
    model.load_state_dict(torch.load(BASE / "distance.pt", map_location="cpu", weights_only=True))
    model.eval().requires_grad_(False).to(device)
    print("Baseline label coverage", label_coverage(), flush=True)
    data = {}
    for seed in TRAINING + HOLDOUT:
        with np.load(OUT / f"views-{seed}.npz") as file:
            road, wide, state, target = [torch.from_numpy(file[key]) for key in file.files]
        for batch in zip(*(a.split(30) for a in (road, wide, state, target))):
            a, b, sensors, labels = [v.to(device) for v in batch]
            feats = {"labels": labels, "sensors": sensors}
            x = ((torch.cat([a, b]).float() - camera.mean) / camera.std).permute(0, 3, 1, 2)
            for i, layer in enumerate([None, camera.net[0], *camera.net[1]]):
                if layer is not None:
                    x = layer(x)
                if i in (0, 3, 4, 5):
                    pooled = F.adaptive_avg_pool2d(x, (24, 64)) if i == 0 else x
                    for key, v in zip(("road", "wide"), pooled.chunk(2)):
                        feats[f"{i}-{key}"] = v.half()
            maps = torch.cat(x.chunk(2), 1)
            proj = model.project(maps)
            feats["projection"] = proj
            pred, _ = model.recurrent(proj[:, None], sensors[:, None])
            feats["plan"] = pred[:, 0]
            for key, v in feats.items():
                data.setdefault(key, []).append(v.cpu())
    n = len(TRAINING) * len(POSES) * 20
    labels = torch.cat(data.pop("labels")).numpy()
    train, test = labels[:n, :6], labels[n:, :6]
    scores = {}

    def report(key, pred):
        scores[key] = metrics(pred, test)
        print(key, scores[key], flush=True)

    report("oracle", geometry(labels[n:, 6:]))
    report("baseline-cold", geometry(torch.cat(data.pop("plan"))[n:].numpy()))
    for key in ("sensors", "projection"):
        report(key, ridge(torch.cat(data.pop(key)).to(device), train))
    for i in (0, 3, 4, 5):
        x = [torch.cat(data.pop(f"{i}-{name}")).to(device) for name in ("road", "wide")]
        for name, v in zip(("road", "wide", "both"), [*x, torch.cat(x, 1)]):
            report(f"{i}-{name}", ridge(v, train))
        del x, v
    (OUT / "probe.json").write_text(json.dumps(scores, indent=2))


def memory_probe():
    """Replay the true 10 Hz history, then vary only the last camera observation."""
    import torch
    from .pid_fit import Camera, Planner
    from .road_scale import OUT as BASE

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Planner(absolute_speed=True)
    model.load_state_dict(torch.load(BASE / "distance.pt", weights_only=True, map_location="cpu"))
    model.to(device).eval().requires_grad_(False)
    camera = Camera().to(device).eval().requires_grad_(False)

    def frames(prefix, seed):
        with np.load(OUT / f"{prefix}-{seed}.npz") as f:
            road, wide, sensors, *targets = [torch.from_numpy(f[k]).to(device) for k in f.files]
        x = torch.cat([model.project(camera(a, b)) for a, b in zip(road.split(32), wide.split(32))])
        return x, sensors, targets

    def regular(z):
        return z.reshape(20, -1, z.shape[-1])[:, :len(POSES)]

    scores = {k: [] for k in (0, 1, 5, 10, 30, 200, "zero dynamics")}
    targets = []
    for seed in HOLDOUT:
        x, sensors, _ = frames("history", seed)
        v, c, labels = frames("expanded", seed)
        targets.append(regular(labels[0])[..., :6].flatten(0, 1).cpu().numpy())
        for key in scores:
            preds = []
            for i in range(20):
                end = (i + 1) * 10
                n = key if isinstance(key, int) else 200
                memory = None
                z = regular(c)[i].clone()
                if n:
                    start = max(0, end - n)
                    values = sensors[None, start:end].clone()
                    if key == "zero dynamics":
                        values[..., 1:] = 0
                        z[:, 1:] = 0
                    _, state = model.recurrent(x[None, start:end], values)
                    memory = tuple(t.repeat(1, len(POSES), 1) for t in state)
                pred, _ = model.recurrent(regular(v)[i, :, None], z[:, None], memory)
                preds.append(pred[:, 0])
            scores[key].append(geometry(torch.cat(preds).cpu().numpy()))
    results = {k: metrics(np.concatenate(v), np.concatenate(targets)) for k, v in scores.items()}
    (OUT / "memory.json").write_text(json.dumps(results, indent=2))
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--spread", action="store_true", help="capture 20 positions over 40 seconds on training roads")
    parser.add_argument("--additional", action="store_true", help="render spread views on the other five training roads")
    args = parser.parse_args()
    if args.spread or args.additional:
        OUT.mkdir(parents=True, exist_ok=True)
        run_many(capture, [(s, True, True) for s in (TRAIN[5:] if args.additional else TRAINING)], 5)
        raise SystemExit
    if args.capture:
        OUT.mkdir(parents=True, exist_ok=True)
        run_many(capture, [(s, args.expanded) for s in TRAINING + HOLDOUT], 5)
    if args.expanded:
        memory_probe()
    else:
        run()

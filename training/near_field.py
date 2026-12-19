"""Tiny lateral readout experiments. Retain the original recurrent speed and bank outputs."""
import argparse
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import pid_plan
from .road_scale import TRAIN
from .visual_probe import OUT, TRAINING, HOLDOUT, POSES, EXTRA, geometry, metrics


VARIANTS = ("wide", "wide-path", "wide-contrast", "ground", "ground-path",
            "ground-contrast", "ground-contrast-path", "ground-spatial",
            "ground-contrast-spatial", "ground-contrast-spatial-spread", "ground-contrast-spatial-spread-ten")


def alternate_moments(array):
    """Take all views of moments 2, 4, ..., 20 from one spread capture."""
    views = len(POSES) + len(EXTRA)
    if len(array) != 20 * views:
        raise ValueError("Expected 20 complete sets of camera poses")
    shape = array.shape[1:]
    return array.reshape(20, views, *shape)[1::2].reshape(-1, *shape)


def grid():
    # Nominal camera calibration only. Sample a road plane 2–26 m in front of the car.
    z, x = torch.meshgrid(torch.linspace(26., 2., 64), torch.linspace(-7., 7., 128), indexing="ij")
    focal = 256 / np.tan(np.radians(60.))
    return torch.stack((x / 256, torch.full_like(z, 1.35 / 96)), -1) * (focal / (z - .12))[..., None]


class Near(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.ground = "ground" in name
        self.contrast = "contrast" in name
        self.register_buffer("grid", grid()[None])
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 5, 2, 2), nn.BatchNorm2d(16), nn.SiLU(),
            nn.Conv2d(16, 24, 3, 2, 1), nn.BatchNorm2d(24), nn.SiLU(),
            nn.Conv2d(24, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.SiLU(),
            nn.Conv2d(32, 16, 3, 1, 1), nn.SiLU(), nn.Flatten(),
            nn.Linear(16 * 8 * 16, 64), nn.SiLU(), nn.Linear(64, 2 + pid_plan.N))

        self.spatial = "spatial" in name
        if self.spatial:
            self.register_buffer("bins", torch.linspace(-7., 7., 128).reshape(32, 4).mean(1))
            self.net = nn.Sequential(
                nn.Conv2d(3, 16, 5, 2, 2), nn.BatchNorm2d(16), nn.SiLU(),
                nn.Conv2d(16, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.SiLU(),
                nn.Conv2d(32, 32, 3, (2, 1), 1), nn.BatchNorm2d(32), nn.SiLU(),
                nn.Conv2d(32, 32, 5, (2, 1), 2), nn.BatchNorm2d(32), nn.SiLU(),
                nn.Conv2d(32, 32, (4, 5), padding=(0, 2)), nn.SiLU(),
                nn.Conv2d(32, 2, 1), nn.Flatten(2))

    def pixels(self, wide):
        x = wide.float().permute(0, 3, 1, 2) / 127.5 - 1
        if self.contrast:
            x = (x - F.avg_pool2d(x, (1, 11), 1, (0, 5), count_include_pad=False)).clamp_min(0.)
        if self.ground:
            return F.grid_sample(x, self.grid.expand(len(x), -1, -1, -1), align_corners=False)
        return F.avg_pool2d(x[:, :, 64:], (2, 4))

    def forward(self, wide):
        scores = self.net(self.pixels(wide))
        if not self.spatial:
            return scores
        return self.pose(scores)

    def pose(self, scores):
        points = (scores.softmax(-1) * self.bins).sum(-1)
        return torch.cat((points[:, :1], points[:, 1:] - points[:, :1]), 1)


def spatial_loss(logits, target, bins):
    # The second point approximates the lane tangent 10 m ahead.
    points = target[:, :2].cumsum(1)
    prob = (-.5 * ((points[:, :, None] - bins) / .35).square()).softmax(-1)
    return -(prob * logits.log_softmax(-1)).sum(-1).mean()


def integrated(pred):
    k = pred[:, 2:] * float(pid_plan.SCALE[0])
    step = k[:, :-1] + k[:, 1:]
    mid = pred[:, 1:2] / 10 - step.cumsum(1) + step / 2
    return pred[:, :1] + 2 * mid.sin().cumsum(1)


def objective(pred, target, path):
    base = F.smooth_l1_loss(pred[:, :2], target[:, :2], beta=.1)
    base += F.smooth_l1_loss(pred[:, 2:], target[:, 2:], beta=.1)
    if path:
        scale = pred.new_tensor([.5, .75, 1., 1.5, 2., 2.5])
        delta = (integrated(pred) - integrated(target))[:, 1:24:4]
        base += .25 * F.smooth_l1_loss(delta / scale, torch.zeros_like(delta), beta=.1)
    return base


def replace(plan, pred):
    output = plan.clone()
    output[:, :2] = pred[:, :2]
    output[:, 3::4] = pred[:, 2:]
    return output


def fit(name, wide, labels, steps=500):
    torch.manual_seed(41)
    model = Near(name).to(wide.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    images = torch.cat([model.pixels(b) for b in wide.split(64)])
    plan = labels[:, 6:].float()
    y = torch.cat((plan[:, :2], plan[:, 3::4]), 1)
    assert y.isfinite().all()
    n = 100 * (len(POSES) + len(EXTRA))
    for _ in range(steps):
        ids = torch.randint(n, (64,), device=images.device)
        opt.zero_grad()
        if model.spatial:
            loss = spatial_loss(model.net(images[ids]), y[ids], model.bins)
        else:
            loss = objective(model.net(images[ids]), y[ids], "path" in name)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        out = torch.cat([model(b) for b in wide[n:].split(64)])
        if model.spatial:
            out = torch.cat((out, torch.zeros_like(y[n:, 2:])), 1)
        pred = replace(plan[n:], out)
        est = geometry(pred.cpu().numpy()).reshape(-1, len(POSES) + len(EXTRA), 6)
        ref = labels[n:, :6].cpu().numpy().reshape(est.shape)
        report = metrics(est[:, :len(POSES)].reshape(-1, 6), ref[:, :len(POSES)].reshape(-1, 6))
        if model.spatial:
            # Spatial models have no independent predictions of future curvature.
            for key in ("mae", "centered"):
                report[key][1:5] = [None] * 4
        large = [i for i, (left, _) in enumerate(POSES + EXTRA) if abs(left) >= 3]
        report["large_offset_mae"] = float(np.mean(abs(est[:, large, 0] - ref[:, large, 0])))
        print(name, report, flush=True)
        (OUT / f"{name}-images.json").write_text(json.dumps(report, indent=2))
    torch.save(model.cpu().state_dict(), OUT / f"{name}.pt")


def export(name, mode):
    from .pid_fit import Camera, Planner, Stream, export_stream
    from .road_scale import OUT as BASE

    if mode == "all" and "spatial" in name:
        raise ValueError("Spatial models only predict pose")

    class Joint(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = Stream(Camera(), Planner(absolute_speed=True))
            self.base.planner.load_state_dict(torch.load(BASE / "distance.pt", weights_only=True, map_location="cpu"))
            self.near = Near(name)
            self.near.load_state_dict(torch.load(OUT / f"{name}.pt", weights_only=True, map_location="cpu"))

        def forward(self, road, wide, scalars, memory):
            plan, memory = self.base(road, wide, scalars, memory)
            pred = self.near(wide)
            rest = plan[:, 3:].reshape(-1, pid_plan.N, 4)
            curve = pred[:, 2:] if mode == "all" else rest[:, :, 0]
            head = pred[:, :2] if mode != "offset" else torch.cat((pred[:, :1], plan[:, 1:2]), 1)
            future = torch.cat((curve[:, :, None], rest[:, :, 1:]), 2)
            return torch.cat((head, plan[:, 2:3], future.flatten(1)), 1), memory

    export_stream(Joint().eval(), OUT / f"{name}-{mode}.onnx", True)


@torch.no_grad()
def stability(names):
    """Compare changes on the same moving expert observations, separate from step response."""
    from .pid_fit import Camera, Planner
    from .road_scale import OUT as BASE

    device = "cuda" if torch.cuda.is_available() else "cpu"
    baseline = Planner(absolute_speed=True)
    baseline.load_state_dict(torch.load(BASE / "distance.pt", weights_only=True, map_location="cpu"))
    baseline.to(device).eval()
    camera = Camera().to(device).eval()
    models = {}
    for name in names:
        model = Near(name)
        model.load_state_dict(torch.load(OUT / f"{name}.pt", weights_only=True, map_location="cpu"))
        models[name] = model.to(device).eval()
    changes = {key: [] for key in ("baseline", *names)}
    for seed in HOLDOUT:
        with np.load(OUT / f"history-{seed}.npz") as data:
            road, wide, sensors = [torch.from_numpy(data[k]).to(device) for k in data.files]
        maps = torch.cat([camera(a, b) for a, b in zip(road.split(32), wide.split(32))])
        plan, _ = baseline(maps, sensors[None])
        for key in changes:
            pred = plan[0] if key == "baseline" else torch.cat([models[key](b) for b in wide.split(32)])
            delta = np.diff(pred[:, :2].cpu().numpy(), axis=0)
            changes[key].append(delta * [1., 18. / np.pi])
    result = {key: np.percentile(abs(np.concatenate(rows)), [50, 95], axis=0).tolist()
              for key, rows in changes.items()}
    (OUT / "stability.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=VARIANTS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stability", action="store_true")
    mode.add_argument("--export", choices=("all", "pose", "offset"))
    args = parser.parse_args()
    if args.stability:
        stability(args.names)
        raise SystemExit
    if args.export:
        for name in args.names:
            export(name, args.export)
        raise SystemExit
    device = "cuda" if torch.cuda.is_available() else "cpu"
    spread = ["spread" in name for name in args.names]
    if any(spread) != all(spread):
        parser.error("Run spread and standard trials separately")
    ten = [name.endswith("-ten") for name in args.names]
    if any(ten) != all(ten):
        parser.error("Run the ten-road trial separately")
    training = TRAIN if all(ten) else TRAINING
    data = []
    for seed in training + HOLDOUT:
        prefix = "spread" if all(spread) and seed in training else "expanded"
        with np.load(OUT / f"{prefix}-{seed}.npz") as file:
            pair = (file["arr_1"], file["arr_3"])
            if all(ten) and seed in training:
                # Every other moment, keeping all paired perturbations together.
                pair = tuple(alternate_moments(a) for a in pair)
            data.append(pair)
    assert sum(len(w) for w, _ in data[:len(training)]) == 100 * (len(POSES) + len(EXTRA))
    wide, labels = [torch.from_numpy(np.concatenate(v)).to(device) for v in zip(*data)]
    for name in args.names:
        fit(name, wide, labels)

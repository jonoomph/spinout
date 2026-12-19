"""Learn a pose correction from matched planner and camera predictions on whole drives."""
import argparse
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .motion_data import CACHE, VALIDATION
from .near_field import Near
from .pid_fit import Camera, Planner, Stream, export_stream
from .road_scale import TRAIN, OUT as BASE
from .signal_check import OUT

VISION = "ground-contrast-spatial-spread-ten"
MODES = ("frame", "history", "motion", "gate")
WIDTH = 16


def inputs(plan, near, state):
    # Offset, heading, road curvature at 0/8/16 m, camera pose, measured dynamics.
    return torch.cat((plan[..., :2], plan[..., 3:20:8], near, state), dim=-1)


class Correction(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.gru = nn.GRU(10, WIDTH, batch_first=True)
        self.out = nn.Linear(WIDTH, 2)

    def forward(self, x, memory=None):
        if self.mode == "frame":
            # Identical architecture and parameter count, with the state reset at every frame.
            h, _ = self.gru(x.reshape(-1, 1, x.size(-1)))
            h = h.reshape(*x.shape[:2], WIDTH)
            memory = None
        else:
            h, memory = self.gru(x, memory)
        correction = self.out(h)
        if self.mode == "gate":
            # Limit each correction to the interval between the two estimates.
            correction = correction.sigmoid() * (x[..., 5:7] - x[..., :2])
        return x[..., :2] + correction, memory


def objective(pred, target, motion):
    loss = F.smooth_l1_loss(pred, target, beta=.1)
    if motion:
        loss = loss + F.smooth_l1_loss(pred.diff(dim=1), target.diff(dim=1), beta=.03)
    return loss


def frozen():
    base = Stream(Camera(), Planner(absolute_speed=True))
    base.planner.load_state_dict(torch.load(BASE / "distance.pt", map_location="cpu", weights_only=True))
    near = Near(VISION)
    near.load_state_dict(torch.load(OUT / f"{VISION}.pt", map_location="cpu", weights_only=True))
    return base.eval().requires_grad_(False), near.eval().requires_grad_(False)


@torch.no_grad()
def prepare(device, extra=""):
    base, near = [m.to(device) for m in frozen()]
    episodes = []
    manifest = f"{extra}.json" if extra else "manifest.json"
    for row in json.loads((CACHE / manifest).read_text()):
        if not row["accepted"]:
            continue
        with np.load(CACHE / f"{row['key']}.npz") as data:
            road, wide, state, pose = [torch.from_numpy(data[k]).to(device)
                                       for k in ("road", "wide", "state", "pose")]
        maps = torch.cat([base.camera(a, b) for a, b in zip(road.split(32), wide.split(32))])
        plan, _ = base.planner(maps, state[None])
        local = torch.cat([near(b) for b in wide.split(32)])
        x = inputs(plan[0], local, state)
        episodes.append((row["seed"], x.cpu(), pose.cpu()))
    if not episodes:
        raise ValueError(f"No accepted examples in {manifest}")
    torch.save(episodes, CACHE / (f"{extra}.pt" if extra else "inputs.pt"))


def batches(episodes, seeds, device):
    selected = [(x, y) for s, x, y in episodes if s in seeds]
    if not selected:
        raise ValueError("No accepted drives for this split")
    groups = []
    for length in sorted({len(x) for x, _ in selected}):
        xs, ys = zip(*[(x, y) for x, y in selected if len(x) == length])
        groups.append((torch.stack(xs).to(device), torch.stack(ys).to(device)))
    return groups


def train(mode, groups, steps=500):
    torch.manual_seed(41)
    model = Correction(mode).to(groups[0][0].device)
    opt = torch.optim.AdamW(model.parameters(), lr=.006)
    for i in range(steps):
        x, y = groups[i % len(groups)]
        pred, _ = model(x)
        loss = objective(pred, y, mode in ("motion", "gate"))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
    return model.eval()


def errors(pred, target):
    """Mean absolute pose, movement and first-second errors in meters and degrees."""
    err = (pred - target) * pred.new_tensor([1., 18 / np.pi])
    out = torch.cat([v.abs().mean((0, 1)) for v in (err, err.diff(dim=1), err[:, :10])])
    return out.cpu().numpy().astype(float).round(4).tolist()


@torch.no_grad()
def score(groups, models):
    results = {}
    for x, target in groups:
        predictions = {"base": x[..., :2], "vision": x[..., 5:7]}
        predictions.update({name: model(x)[0] for name, model in models.items()})
        for name, pred in predictions.items():
            values = errors(pred, target)
            print(len(x), x.size(1), name, values, flush=True)
            results[f"{x.size(1)}-{name}"] = values
    return results


class Joint(nn.Module):
    def __init__(self, correction):
        super().__init__()
        self.base, self.near = frozen()
        self.correction = correction

    def forward(self, road, wide, scalars, memory):
        plan, state = self.base(road, wide, scalars, memory[:, :256])
        x = inputs(plan, self.near(wide), scalars)
        pose, h = self.correction(x[:, None], memory[:, 256:].unsqueeze(0))
        if h is not None:
            state = torch.cat((state, h[0]), 1)
        return torch.cat((pose[:, 0], plan[:, 2:]), 1), state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--push", dest="extra", action="store_const", const="push")
    mode.add_argument("--student", dest="extra", action="store_const", const="student")
    parser.add_argument("--export", nargs="+", choices=MODES)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.prepare:
        prepare(device, args.extra)
    episodes = torch.load(CACHE / "inputs.pt", weights_only=True, map_location="cpu")
    prefix = f"{args.extra}-" if args.extra else ""
    if args.extra:
        episodes += torch.load(CACHE / f"{args.extra}.pt", weights_only=True, map_location="cpu")
    groups = batches(episodes, TRAIN, device)
    models = {name: train(name, groups) for name in args.export or MODES}
    for seeds, split in [(TRAIN, "train"), (VALIDATION, "validation")]:
        results = score(batches(episodes, seeds, device), models)
        (CACHE / f"{prefix}{split}.json").write_text(json.dumps(results, indent=2))
    for name in args.export or ():
        model = Joint(models[name].cpu()).eval()
        torch.save(model.correction.state_dict(), CACHE / f"{prefix}{name}.pt")
        width = 256 if name == "frame" else 256 + WIDTH
        export_stream(model, OUT / f"fusion-{prefix}{name}.onnx", True, width)

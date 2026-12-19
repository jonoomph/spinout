"""Dual-camera lane perception experiment. Ground truth is only read by the loss and scorer."""
import argparse
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import pid_plan
from .near_field import Near
from .perception_data import CACHE, STATIONS, TEST, TRAIN, VALIDATION
from .pid_fit import Camera, Planner
from .road_scale import OUT as BASE
from .signal_check import OUT

REFERENCE = "ground-contrast-spatial-motion-tuned"
N = len(STATIONS)


def backbone():
    camera = Camera()
    tail = camera.net[-1][-1]
    camera.net[-1][-1] = nn.Identity()
    planner = Planner(absolute_speed=True)
    planner.load_state_dict(torch.load(BASE / "distance.pt", map_location="cpu", weights_only=True))
    return camera, tail, planner


def final_maps(features, tail):
    return torch.cat(tail(torch.cat(features.chunk(2, 1))).chunk(2), 1)


@torch.no_grad()
def prepare(device):
    camera, tail, planner = backbone()
    near = Near(REFERENCE)
    near.load_state_dict(torch.load(OUT / f"{REFERENCE}.pt", map_location="cpu", weights_only=True))
    for net in (camera, tail, planner, near):
        net.eval().to(device)
    for seed in TRAIN + VALIDATION + TEST:
        with np.load(CACHE / f"{seed}.npz") as data:
            road, wide, state, pose, geometry = (torch.from_numpy(data[k]).to(device)
                                                 for k in ("road", "wide", "state", "pose", "geometry"))
            count = int(data["continuous"])
        features = torch.cat([camera(a, b) for a, b in zip(road.split(32), wide.split(32))])
        # The current preview checkpoint uses a wide-camera pose and the joint LSTM's curvature.
        maps = torch.cat([final_maps(x, tail) for x in features.split(32)])
        normal, _ = planner(maps[:count], state[None, :count])
        shifted, _ = planner(maps[count:], state[count:, None])
        plan = torch.cat((normal[0], shifted[:, 0]))
        plan[:, :2] = torch.cat([near(x) for x in wide.split(32)])
        torch.save(dict(maps=features.half().cpu(), pose=pose.cpu(), geometry=geometry.cpu(),
                        reference=plan.cpu(), continuous=count), CACHE / f"{seed}.pt")
        print("encoded", seed, flush=True)


class LaneReader(nn.Module):
    """Retain spatial detail from both pretrained views. No road-plane warp."""
    def __init__(self):
        super().__init__()
        self.reduce = nn.Sequential(nn.Conv2d(640, 32, 1, bias=False), nn.BatchNorm2d(32), nn.SiLU(),
                                    nn.Conv2d(32, 24, 3, (2, 1), 1, bias=False), nn.BatchNorm2d(24), nn.SiLU(),
                                    nn.Conv2d(24, 16, 3, (2, 1), 1), nn.SiLU(), nn.Flatten(),
                                    nn.Linear(16 * 3 * 32, 128), nn.SiLU())
        self.read = nn.Linear(128, 2 + 3 * N)
        self.uncertainty = nn.Linear(128, 2 + 3 * N)
        scales = 1. + STATIONS / 10.
        self.register_buffer("scale", torch.tensor(np.r_[1., 1., np.tile(scales, 3)], dtype=torch.float32))
        self.register_buffer("mean", torch.tensor([0., 0.] + [0.] * N + [-1.6] * N + [1.6] * N))

    def forward(self, maps):
        h = self.reduce(maps.float())
        pred = self.read(h) * self.scale + self.mean
        # Predicted error in the same units as the geometry. No gradient into the encoder.
        error = F.softplus(self.uncertainty(h.detach())) * self.scale
        return pred, error


def objective(pred, target, scale):
    good = target.isfinite()
    diff = (pred - target.nan_to_num()) / scale
    err = F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=.15, reduction="none")
    return err[:, :2].mean() + err[:, 2:].masked_fill(~good[:, 2:], 0.).mean()


def load(seed, device):
    row = torch.load(CACHE / f"{seed}.pt", weights_only=True, mmap=True, map_location="cpu")
    y = torch.cat((row["pose"], row["geometry"].flatten(1)), 1)
    return row["maps"].to(device), y.to(device), row["continuous"], row["reference"]


def train(device, epochs=16):
    torch.manual_seed(41)
    model = LaneReader().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.00008)
    rows = [load(s, "cpu") for s in TRAIN]
    x = torch.cat([r[0] for r in rows]).to(device)
    y = torch.cat([r[1] for r in rows]).to(device)
    del rows
    for epoch in range(epochs):
        total = 0.
        for idx in torch.randperm(len(y), device=device).split(96):
            opt.zero_grad()
            target = y[idx]
            pred, uncertainty = model(x[idx])
            loss = objective(pred, target, model.scale)
            error = (pred.detach() - target).abs().nan_to_num()
            loss = loss + (((uncertainty - error) / model.scale).square() * target.isfinite()).mean()
            loss.backward()
            opt.step()
            total += loss.detach() * len(idx)
        schedule.step()
        print(epoch + 1, round(float(total) / len(y), 5), flush=True)
    torch.save(model.state_dict(), CACHE / "frame.pt")


def reference_geometry(plan):
    """Same arc-length integration and sign convention as pid_plan.path."""
    k = plan[:, 3::4] * float(pid_plan.SCALE[0])
    change = k[:, 1:] + k[:, :-1]
    mid = plan[:, 1:2] / 10 - change.cumsum(1) + .5 * change
    center = torch.cat((plan[:, :1], plan[:, :1] + (2 * mid.sin()).cumsum(1)), 1)
    lo = (STATIONS // 2).astype(int)
    hi = np.ceil(STATIONS / 2).astype(int)
    return torch.cat((plan[:, :2], (center[:, lo] + center[:, hi]) / 2), 1)


def fitted_geometry(pred):
    """Measure what the PID gets after the same fit used in the ONNX export."""
    lateral = pred[:, :2 + N] @ curve_fit().T
    plan = pred.new_zeros((len(pred), pid_plan.SIZE))
    plan[:, :2], plan[:, 3::4] = lateral[:, :2], lateral[:, 2:]
    return reference_geometry(plan)


def metrics(pred, y, continuous):
    diff = pred - y[:, :pred.size(1)]
    e = diff.abs().nanmean(0)
    deg = 18 / np.pi
    result = dict(offset_m=e[0], heading_deg=e[1] * deg, center10_m=e[7], center30_m=e[10])
    if pred.size(1) > N + 2:
        edges = e[2 + N:].reshape(2, N)
        result.update(edges10_m=edges[:, 5].mean(), edges30_m=edges[:, 8].mean())
    if continuous:
        change = diff.diff(dim=0).abs().mean(0)
        result.update(offset_change_m=change[0], heading_change_deg=change[1] * deg)
    return {k: round(float(v), 5) for k, v in result.items()}


def weights(model, name, device):
    model.load_state_dict(torch.load(CACHE / f"{name}.pt", weights_only=True, map_location="cpu"))
    return model.eval().to(device)


@torch.no_grad()
def predictions(reader, seed, device):
    x, y, n, plan = load(seed, device)
    p, err = [torch.cat(v) for v in zip(*(reader(m) for m in x.split(64)))]
    return p, err, y, n, reference_geometry(plan)


@torch.no_grad()
def check_views(device, seeds, group):
    """Mismatch one camera by half a drive to test reliance on each view."""
    model = weights(LaneReader(), "frame", device)
    rows = []
    for seed in seeds:
        maps, y, n, _ = load(seed, device)
        road, wide = maps[:n].chunk(2, dim=1)
        for name, a, b in (("paired", road, wide), ("road-shuffled", road.roll(n // 2, 0), wide),
                           ("wide-shuffled", road, wide.roll(n // 2, 0))):
            pred = torch.cat([model(x)[0] for x in torch.cat((a, b), 1).split(64)])
            rows.append(dict(seed=seed, input=name, **metrics(pred, y[:n], True)))
    (CACHE / f"{group}-views.json").write_text(json.dumps(rows, indent=2))
    for name in ("paired", "road-shuffled", "wide-shuffled"):
        print(name, {key: round(float(np.mean([r[key] for r in rows if r["input"] == name])), 4)
                     for key in ("offset_m", "heading_deg", "center10_m", "center30_m")})


@torch.no_grad()
def score(device, seeds, group, temporal=None):
    reader = weights(LaneReader(), "frame", device)
    if temporal:
        memory = weights(History(), temporal, device)
    rows = []
    for seed in seeds:
        p, _, y, n, ref = predictions(reader, seed, device)
        variants = {"reference": ref, "frame": p.cpu(), "frame-pid": fitted_geometry(p.cpu())}
        if temporal:
            with np.load(CACHE / f"{seed}.npz") as data:
                state = torch.from_numpy(data["state"]).to(device)
            history, _ = memory(p[None, :n], state[None, :n])
            single, _ = memory(p[n:, None], state[n:, None])
            variants[temporal] = torch.cat((history[0], single[:, 0])).cpu()
            variants[temporal + "-pid"] = fitted_geometry(variants[temporal])
        y = y.cpu()
        for name, pred in variants.items():
            for kind, idx in [("drive", slice(n)), ("shift", slice(n, None))]:
                rows.append(dict(seed=seed, model=name, kind=kind,
                                 **metrics(pred[idx], y[idx], kind == "drive")))
    (CACHE / f"{group}.json").write_text(json.dumps(rows, indent=2))
    for name in variants:
        for kind in ("drive", "shift"):
            selected = [r for r in rows if r["model"] == name and r["kind"] == kind]
            print(group, name, kind, {k: round(float(np.mean([r[k] for r in selected])), 4)
                                      for k in list(selected[0])[3:]}, flush=True)


class History(nn.Module):
    """Use changes in visual estimates and measured motion over a whole drive."""
    width = 32

    def __init__(self):
        super().__init__()
        # Position, heading and lane center up to 20 m, plus measured motion.
        self.gru = nn.GRU(13, self.width, batch_first=True)
        self.delta = nn.Linear(self.width, 2)

    def forward(self, pred, state, memory=None):
        h, memory = self.gru(torch.cat((pred[..., :10], 3 * state), -1), memory)
        return torch.cat((pred[..., :2] + self.delta(h), pred[..., 2:]), -1), memory


@torch.no_grad()
def returns(reader, device):
    """Frozen camera estimates from the previously accepted full expert recoveries."""
    from .motion_data import CACHE as motion

    camera = backbone()[0].eval().to(device)
    rows = []
    for entry in json.loads((motion / "manifest.json").read_text()):
        if entry["accepted"] and entry["seed"] in TRAIN and "-return-" in entry["key"]:
            with np.load(motion / (entry["key"] + ".npz")) as data:
                road, wide, state, y = [torch.from_numpy(data[k]).to(device)
                                        for k in ("road", "wide", "state", "pose")]
            pred = torch.cat([reader(camera(a, b))[0] for a, b in zip(road.split(32), wide.split(32))])
            rows.append((pred, state, y))
    return tuple(torch.stack(items) for items in zip(*rows))


def train_history(device, recover=False):
    torch.manual_seed(41)
    reader = weights(LaneReader(), "frame", device)
    drives = []
    for seed in TRAIN:
        p, _, y, n, _ = predictions(reader, seed, device)
        with np.load(CACHE / f"{seed}.npz") as data:
            state = torch.from_numpy(data["state"]).to(device)
        drives.append((p[:n], state[:n], y[:n, :2]))
    pred, state, target = [torch.stack(v) for v in zip(*drives)]
    model = History().to(device)
    extra = returns(reader, device) if recover else None
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    for step in range(300):
        opt.zero_grad()
        x, sensors, labels = extra if recover and step % 2 else (pred, state, target)
        corrected, _ = model(x, sensors)
        diff = corrected[..., :2] - labels
        loss = F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=.05)
        loss += F.smooth_l1_loss(corrected[..., :2].diff(dim=1), labels.diff(dim=1), beta=.03)
        loss.backward()
        opt.step()
    torch.save(model.state_dict(), CACHE / ("returns.pt" if recover else "history.pt"))


def curve_fit():
    """Regularized small-angle fit to lane center samples, with left-positive curvature.

    Fit offset, heading * 10 and curvature / .02, the same units used by pid_plan.
    Smooth curvature instead of taking two noisy finite differences of camera predictions.
    """
    basis = np.eye(pid_plan.N)
    turns = (basis[:, 1:] + basis[:, :-1]) * float(pid_plan.SCALE[0])
    arc = -2 * np.cumsum(np.cumsum(turns, 1) - .5 * turns, 1)
    arc = np.column_stack((np.zeros(pid_plan.N), arc))
    sampled = np.stack([np.interp(STATIONS, pid_plan.METRES, row) for row in arc], 1)
    center = np.column_stack((np.ones(N), STATIONS / 10, sampled))
    design = np.vstack((np.eye(2, center.shape[1]), center))
    weights = 1 / np.r_[.12, .18, .14 + (STATIONS / 35) ** 2]
    smooth = np.pad(np.diff(basis, axis=0), ((0, 0), (2, 0)))
    system = np.vstack((weights[:, None] * design, 4 * smooth))
    return torch.tensor(np.linalg.pinv(system)[:, :len(weights)] * weights, dtype=torch.float32)


class Drive(nn.Module):
    """New lateral plan. Reuse the frozen shared encoder, speed, bank and controller."""
    def __init__(self, temporal, lane_memory=None):
        super().__init__()
        self.camera, self.tail, self.planner = backbone()
        self.reader = weights(LaneReader(), "frame", "cpu")
        self.history = weights(History(), temporal, "cpu") if temporal else None
        self.lane_memory = lane_memory
        self.state_width = 256 + (History.width if temporal else 0)
        self.register_buffer("fit", curve_fit())

    def forward(self, road, wide, scalars, memory):
        maps = self.camera(road, wide)
        plan, (h, c) = self.planner(final_maps(maps, self.tail), scalars[:, None],
                                    memory[:, :256].unsqueeze(0).chunk(2, dim=2))
        next_state = [h[0], c[0]]
        pred, error = self.reader(maps)
        if self.history is not None:
            pred, extra = self.history(pred[:, None], scalars[:, None], memory[:, 256:self.state_width].unsqueeze(0))
            pred = pred[:, 0]
            next_state.append(extra[0])
        if self.lane_memory is not None:
            pred, past = self.lane_memory(pred, scalars, memory[:, self.state_width:])
            next_state.append(past)
        lateral = pred[:, :2 + N] @ self.fit.T
        longitudinal = plan[:, 0, 3:].reshape(-1, pid_plan.N, 4)[:, :, 1:]
        future = torch.cat((lateral[:, 2:, None], longitudinal), 2)
        combined = torch.cat((lateral[:, :2], plan[:, 0, 2:3], future.flatten(1)), 1)
        return combined, torch.cat(next_state, 1), pred[:, 2:], error[:, 2:]


def export(temporal, *, lane_memory=None, name=None, reader_state=None):
    name = name or temporal or "frame"
    model = Drive(temporal, lane_memory).eval()
    if reader_state is not None:
        model.reader.load_state_dict(reader_state)
    image = torch.zeros(1, 192, 512, 3, dtype=torch.uint8)
    memory = torch.zeros(1, model.state_width + (lane_memory.width if lane_memory is not None else 0))
    path = OUT / f"perception-{name}.onnx"
    torch.onnx.export(model, (image, image.clone(), torch.zeros(1, 3), memory), str(path),
                      external_data=False, input_names=["road", "wide", "scalars", "memory"],
                      output_names=["distance_plan", "next_memory", "lanes", "lane_error"])
    return path


def confirm(name):
    """Complete the 23 roads after the seven-road screen, using the same expert checks."""
    from .road_scale import compare, evaluate
    from .sim import run_many

    rows = json.loads((OUT / f"perception-{name}-full.json").read_text())
    completed = {r["seed"] for r in rows}
    files = [BASE / "reserved-expert.json", OUT / "new-expert.json", BASE / "train-expert.json"]
    refs = [r for path in files for r in json.loads(path.read_text()) if r["seed"] not in completed]
    jobs = [("joint", r["seed"], "normal", OUT / f"perception-{name}.onnx") for r in refs]
    for r, ref in zip(run_many(evaluate, jobs, 7), refs, strict=True):
        r.update(compare(r, ref))
        rows.append(r)
    (OUT / f"perception-{name}-complete.json").write_text(json.dumps(rows, indent=2))
    print(name, [(r["seed"], r["passed"], r["ended"]) for r in rows], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train", "score", "check-views", "export", "confirm"))
    parser.add_argument("--variant", choices=("frame", "history", "returns"), default="frame")
    parser.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    temporal = None if args.variant == "frame" else args.variant
    if args.action == "prepare":
        prepare(device)
    elif args.action == "train":
        if temporal:
            train_history(device, temporal == "returns")
        else:
            train(device)
    elif args.action in ("score", "check-views"):
        seeds = {"train": TRAIN, "validation": VALIDATION, "test": TEST}[args.split]
        if args.action == "score":
            score(device, seeds, f"{args.split}-{args.variant}", temporal)
        else:
            check_views(device, seeds, args.split)
    elif args.action == "export":
        export(temporal)
    elif args.action == "confirm":
        confirm(args.variant)

"""Compare consecutive lane estimates at the same places on the road."""
import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F

from .perception import (CACHE, N, STATIONS, TEST, TRAIN, VALIDATION, History,
                         LaneReader, fitted_geometry, load, metrics, objective, weights)
from .sim import FPS


def advance(state):
    """Estimate travel and yaw from the 10 Hz sensor samples used by pid_plan.sensors."""
    avg = (state[..., 1:, :] + state[..., :-1, :]) * (.5 / FPS)
    return avg[..., 0] * 30., avg[..., 2] / 3.


def sample(lines, at, stations):
    """Linear interpolation over distance for each lane in parallel."""
    # Interval weights permit a small extrapolation at the far end.
    t = (at[..., None] - stations[:-1]) / (stations[1:] - stations[:-1])
    ramp = torch.cat((t[..., :-1].clamp(0., 1.), t[..., -1:].clamp_min(0.)), -1)
    return lines[..., :1] + lines.diff(dim=-1) @ ramp.transpose(-1, -2)


def changes(pred, target, distance, stations):
    """Compare *errors* at matched locations, so a real turn or push isn't jitter."""
    residual = pred - target
    at = stations[:-1] + distance[..., None]
    previous = sample(residual[..., :-1, :, :].nan_to_num(), at, stations)
    current = residual[..., 1:, :, :-1]
    valid = current.isfinite() & (at <= stations[-1]).unsqueeze(-2)
    # Only require finite samples in the previous frame's bracketing interval.
    missing = (~residual[..., :-1, :, :].isfinite()).float()
    valid = valid & (sample(missing, at, stations) < 1e-5)
    return (current - previous).masked_fill(~valid, torch.nan)


def road(seed, device):
    x, y, n, _ = load(seed, device)
    with np.load(CACHE / f"{seed}.npz") as data:
        sensors = torch.from_numpy(data["state"][:n]).to(device)
    return x, y, sensors


def train(device, steps=100):
    """Matched continuation, with and without a penalty on changing lane errors."""
    torch.manual_seed(41)
    roads = [road(seed, device) for seed in TRAIN]
    stations = torch.as_tensor(STATIONS, device=device, dtype=torch.float32)
    for name, coefficient in (("control", 0.), ("consistent", 1.)):
        reader = weights(LaneReader(), "frame", device)
        # Batch norm stays frozen. Each update contains a single correlated scene.
        opt = torch.optim.AdamW(reader.parameters(), lr=.00008)
        for step in range(steps):
            x, y, sensors = roads[step % len(roads)]
            n = len(sensors)
            opt.zero_grad()
            pred, error = reader(x)
            loss = objective(pred, y, reader.scale)
            truth = (pred.detach() - y).abs().nan_to_num()
            loss += (((error - truth) / reader.scale).square() * y.isfinite()).mean()
            if coefficient:
                # Only the uninterrupted drive contributes temporal labels.
                drift = changes(pred[:n, 2:].reshape(n, 3, N), y[:n, 2:].reshape(n, 3, N),
                                advance(sensors)[0], stations)
                diff = drift.nan_to_num() / (1 + stations[:-1] / 10)
                loss += coefficient * F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=.03)
            loss.backward()
            opt.step()
        torch.save(reader.state_dict(), CACHE / f"{name}.pt")
        print("trained", name, float(loss.detach()), flush=True)


def measure(pred, y, sensors):
    fitted = fitted_geometry(pred)
    result = metrics(fitted, y, True)
    stations = torch.tensor(STATIONS, dtype=pred.dtype)
    distance, _ = advance(sensors)
    lines = pred[:, 2:].reshape(-1, 3, N)
    target = y[:, 2:].reshape(-1, 3, N)
    plan = changes(fitted[:, None, 2:], target[:, :1], distance, stations).abs()
    edges = changes(lines[:, 1:], target[:, 1:], distance, stations).abs()
    for key, diff in (("path", plan), ("edge", edges)):
        for i in (5, 8):
            at = diff[..., i]
            result[f"{key}{int(stations[i])}_change_m"] = float(at.nanmean())
            result[f"{key}{int(stations[i])}_p95_m"] = float(torch.nanquantile(at, .95))
    result["edges30_m"] = float((lines[:, 1:, 8] - target[:, 1:, 8]).abs().nanmean())
    return result


@torch.no_grad()
def drive_predictions(reader, history, x, state):
    n = len(state)
    pred = torch.cat([reader(batch)[0] for batch in x[:n].split(64)])
    corrected, _ = history(pred[None], state[None])
    return corrected[0]


@torch.no_grad()
def score(device, seeds, group, models):
    readers = {name: weights(LaneReader(), name, device) for name in ("frame", "control", "consistent")}
    history = weights(History(), "returns", device)
    rows = []
    for seed in seeds:
        x, y, state = road(seed, device)
        n = len(state)
        pred = drive_predictions(readers["frame"], history, x, state)
        for name in models:
            if name == "returns":
                current = pred
            elif name in readers:
                current = drive_predictions(readers[name], history, x, state)
            else:
                current = track(pred, state, name)
            rows.append(dict(seed=seed, model=name, **measure(current.cpu(), y[:n].cpu(), state.cpu())))
    (CACHE / f"temporal-{group}.json").write_text(json.dumps(rows, indent=2))
    for name in models:
        selected = [r for r in rows if r["model"] == name]
        print(group, name, {k: round(float(np.mean([r[k] for r in selected])), 4)
                            for k in list(rows[0])[2:]}, flush=True)


class LaneMemory(torch.nn.Module):
    """Blend observations of the same lane in the current car frame, newest first."""
    length = 5
    channels = 3 * N + 4  # center and edges, sensors and a valid bit
    width = (length - 1) * channels

    def __init__(self, mode="aligned"):
        super().__init__()
        self.mode = mode
        self.register_buffer("stations", torch.tensor(STATIONS, dtype=torch.float32))
        self.logits = torch.nn.Parameter(torch.zeros(self.length, N))

    def observations(self, pred, state):
        if self.mode == "pose":
            # Keep the current offset and heading from the trained GRU. Only
            # aggregate how the three curves depart from that local tangent.
            state = torch.cat((pred[..., :2], torch.zeros_like(state[..., :1])), -1)
        return torch.cat((pred[..., 2:], state, torch.ones_like(state[..., :1])), dim=-1)

    def windows(self, pred, state):
        """Vectorize all ticks for training without crossing episode boundaries."""
        x = self.observations(pred, state)
        padded = F.pad(x, (0, 0, self.length - 1, 0))
        return padded.unfold(-2, self.length, 1).transpose(-1, -2).flip(-2)

    def project(self, window):
        """Approximate short-range ego motion from measured speed and yaw rate."""
        state = window[..., -4:-1]
        lines = window[..., :-4].unflatten(-1, (3, N))
        if self.mode == "average":
            return lines
        if self.mode == "pose":
            delta = state[..., :1, :] - state
            shift = delta[..., :1] + delta[..., 1:2] * self.stations / 10
            return lines + shift.unsqueeze(-2)
        ds, dyaw = advance(state)
        distance = ds.cumsum(-1)
        yaw = dyaw.cumsum(-1)
        # Travel during a yaw change also moves the car sideways in the old frame.
        lateral = (dyaw * (distance - ds * .5)).cumsum(-1)
        at = self.stations + distance[..., None]
        shifted = sample(lines[..., 1:, :, :], at, self.stations)
        shift = lateral[..., None] + yaw[..., None] * self.stations
        return torch.cat((lines[..., :1, :, :], shifted - shift.unsqueeze(-2)), -3)

    def combine(self, candidates, valid):
        logits = self.logits.masked_fill(~valid[..., None], -1e4)
        weights = logits.softmax(dim=-2)
        return (weights.unsqueeze(-2) * candidates).sum(-3)

    def forward(self, pred, state, memory):
        window = torch.cat((self.observations(pred, state)[:, None],
                            memory.reshape(-1, self.length - 1, self.channels)), dim=1)
        lines = self.combine(self.project(window), window[..., -1] > 0)
        return torch.cat((pred[:, :2], lines.flatten(1)), 1), window[:, :-1].flatten(1)


def train_memory(device):
    """Learn how much history to trust at each distance, shared by all three curves."""
    reader = weights(LaneReader(), "frame", device)
    history = weights(History(), "returns", device)
    memory = LaneMemory().to(device)
    drives = []
    for seed in TRAIN:
        x, y, state = road(seed, device)
        pred = drive_predictions(reader, history, x, state)
        window = memory.windows(pred, state)
        drives.append((memory.project(window), window[..., -1] > 0,
                       y[:len(state), 2:].reshape(-1, 3, N), advance(state)[0]))
    candidates, valid, target, distance = [torch.stack(group) for group in zip(*drives)]
    opt = torch.optim.Adam(memory.parameters(), lr=.05)
    scale = 1 + memory.stations / 10
    for _ in range(200):
        opt.zero_grad()
        pred = memory.combine(candidates, valid)
        residual = (pred - target).nan_to_num() / scale
        drift = changes(pred, target, distance, memory.stations).nan_to_num() / scale[:-1]
        loss = F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=.05)
        loss += F.smooth_l1_loss(drift, torch.zeros_like(drift), beta=.03)
        loss.backward()
        opt.step()
    torch.save(memory.state_dict(), CACHE / "aligned.pt")


def make_memory(name, device):
    model = LaneMemory(name).to(device)
    return weights(model, name, device) if name == "aligned" else model


def track(pred, state, name):
    memory = make_memory(name, pred.device)
    window = memory.windows(pred, state)
    lines = memory.combine(memory.project(window), window[..., -1] > 0)
    return torch.cat((pred[..., :2], lines.flatten(-2)), -1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "score", "export"))
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.action == "train":
        train(device)
        train_memory(device)
    elif args.action == "score":
        for split, seeds in (("validation", VALIDATION), ("test", TEST)):
            score(device, seeds, split, ("returns", "control", "consistent", "average", "projected", "aligned", "pose"))
    else:
        from .perception import export
        for name in ("aligned", "average", "pose"):
            export("returns", lane_memory=make_memory(name, "cpu"), name=name)

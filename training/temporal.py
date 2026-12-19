"""Compare consecutive lane estimates at the same places on the road."""
import torch
from torch.nn import functional as F

from .perception import N, STATIONS, fitted_geometry, metrics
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


def make_memory(name, device):
    return LaneMemory(name).to(device)


def track(pred, state, name):
    memory = make_memory(name, pred.device)
    window = memory.windows(pred, state)
    lines = memory.combine(memory.project(window), window[..., -1] > 0)
    return torch.cat((pred[..., :2], lines.flatten(-2)), -1)

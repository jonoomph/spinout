"""Learn speed plans and traffic controls with the existing dual-camera lane model frozen."""
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from . import pid_plan
from .perception import Drive, final_maps
from .perception_scale import load_reader
from .temporal import make_memory, track


def restore(source, number):
    model = Drive("returns", make_memory("pose", "cpu"))
    model.reader.load_state_dict(load_reader(source, number))
    return model.eval().requires_grad_(False)


def visual(maps):
    return F.avg_pool2d(maps, 4).flatten(1)


def inputs(images, state, plan):
    return torch.cat((images, state * 3, plan[:, 3::4].abs(), plan[:, 4:6]), -1)


@torch.no_grad()
def encode(base, path, device):
    """Batch expensive image work. Recurrent state begins and ends at the scene boundary."""
    with np.load(path) as data:
        road, wide = (torch.from_numpy(data[k]) for k in ("road", "wide"))
        state, label, control = (torch.tensor(data[k], device=device, dtype=torch.float32)
                                 for k in ("state", "label", "control"))
    rows = []
    for a, b in zip(road.split(32), wide.split(32)):
        maps = base.camera(a.to(device), b.to(device))
        pred, _ = base.reader(maps)
        features = base.planner.project(final_maps(maps, base.tail))
        rows.append((visual(maps), pred, features))
    images, pred, features = (torch.cat(v) for v in zip(*rows))
    pred, _ = base.history(pred[None], state[None])
    lanes = track(pred[0], state, "pose")
    lateral = lanes[:, :base.fit.size(1)] @ base.fit.T
    original = base.planner.recurrent(features[None], state[None])[0][0]
    plan = original.clone()
    plan[:, :2] = lateral[:, :2]
    plan[:, 3::4] = lateral[:, 2:]
    x = inputs(images, state, plan)
    return x.half(), state, label, control, plan


@torch.no_grad()
def verify(model, path, sample):
    """Check stream outputs against the standalone ONNX on consecutive real frames."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    memory = np.zeros((1, session.get_inputs()[-1].shape[1]), np.float32)
    error = []
    with np.load(sample) as data:
        frames = [data[k][:12] for k in ("road", "wide", "state")]
    frames[0] = frames[0][:, -session.get_inputs()[0].shape[1]:]
    for a, b, c in zip(*frames):
        feed = dict(road=a[None], wide=b[None], scalars=c[None], memory=memory)
        actual = session.run(None, feed)
        expected = model(*(torch.from_numpy(v) for v in feed.values()))
        error.append(max(float(np.abs(x.numpy() - y).max()) for x, y in zip(expected, actual, strict=True)))
        memory = actual[1]
    if not np.isfinite(error).all() or max(error) > .001:
        raise ValueError(f"Model does not match {path}: {max(error)}")
    return max(error)


class Speed(nn.Module):
    """Whole-drive recurrent speed and acceleration plan with traffic supervision."""
    width = 64
    extra = 3 + pid_plan.N + 2

    def __init__(self, dim, visual_controls=False):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(dim - self.extra, elementwise_affine=False),
                                     nn.Linear(dim - self.extra, 64), nn.LayerNorm(64), nn.SiLU())
        self.gru = nn.GRU(64 + self.extra, self.width, batch_first=True)
        self.read = nn.Linear(self.width, 2 * pid_plan.N + 7)
        self.traffic = None
        if visual_controls:
            self.read = nn.Linear(self.width, 2 * pid_plan.N + 1)
            self.traffic = nn.Linear(64, 6)
        self.drop = nn.Dropout(.25 if visual_controls else 0.)

    def forward(self, x, state, memory=None):
        image = self.project(self.drop(x[..., :-self.extra].float()))
        h, memory = self.gru(torch.cat((image, x[..., -self.extra:].float()), -1), memory)
        # Absolute speed in units of 5 m/s centered at 10, acceleration in units of 3 m/s².
        out = self.read(h)
        if self.traffic is not None:
            # This head cannot rely on the expert slowing down to identify a sign.
            out = torch.cat((out, self.traffic(image)), -1)
        v, a, stop, kind, distance = out.split((pid_plan.N, pid_plan.N, 1, 5, 1), -1)
        return v + 2 - state[..., :1] * 6, a, stop, kind, distance, memory


def combine(plan, result):
    v, a, stop, _, distance, _ = result
    stop_distance = torch.where(stop > 0, distance.clamp(0, 1), torch.ones_like(distance))
    future = torch.stack((plan[..., 3::4], v, a, plan[..., 6::4]), -1)
    return torch.cat((plan[..., :2], stop_distance, future.flatten(-2)), -1)


class Driver(nn.Module):
    def __init__(self, base, speed):
        super().__init__()
        self.base = base
        self.speed = speed
        self.width = base.state_width + base.lane_memory.width + speed.width

    def forward(self, road, wide, scalars, memory):
        maps = self.base.camera(road, wide)
        plan, past, lanes, error = self.base.from_maps(maps, scalars, memory[:, :-self.speed.width])
        x = inputs(visual(maps), scalars, plan)
        prediction = self.speed(x[:, None], scalars[:, None], memory[:, -self.speed.width:][None])
        updated = combine(plan[:, None], prediction)[:, 0]
        return updated, torch.cat((past, prediction[-1][0]), 1), lanes, error


def export(model, path):
    image = torch.zeros(1, 192, 512, 3, dtype=torch.uint8)
    torch.onnx.export(model, (image, image.clone(), torch.zeros(1, 3), torch.zeros(1, model.width)),
                      str(path), external_data=False, input_names=["road", "wide", "scalars", "memory"],
                      output_names=["distance_plan", "next_memory", "lanes", "lane_error"])


def batch(rows):
    data = [pad_sequence(v, batch_first=True) for v in zip(*rows)]
    lengths = torch.tensor([len(r[0]) for r in rows], device=data[0].device)
    valid = torch.arange(data[0].size(1), device=lengths.device)[None] < lengths[:, None]
    return *data, valid


def loss(pred, target, control, valid):
    v, a, stop, kind, distance, _ = pred
    active = (target[..., 2:3] <= np.log(81.) / np.log(101.)).float()
    cls = control[..., 0].long()
    line = torch.log1p(control[..., 1:2]) / np.log(101.)

    def error(x, y):
        return F.smooth_l1_loss(x, y, beta=.1, reduction="none").mean(-1)
    speed = error(v, target[..., 4::4])
    accel = error(a, target[..., 5::4])
    must_stop = F.binary_cross_entropy_with_logits(stop, active, reduction="none").squeeze(-1)
    traffic = F.cross_entropy(kind.transpose(1, 2), cls, reduction="none")
    location = error(distance, line) * (cls != 0)
    total = speed + accel + .3 * must_stop + .15 * traffic + 3 * location
    return (total * valid).sum() / valid.sum()


def metrics(plan, target, valid):
    speed = (plan[..., 4::4] - target[..., 4::4]).abs() * 5
    accel = (plan[..., 5::4] - target[..., 5::4]).abs() * 3
    # Match stop presence within approximately 39 m, where braking matters.
    active = target[..., 2] < .8
    predicted = plan[..., 2] < .8

    def mean(value, mask=valid):
        return round(float(value[mask].float().mean()), 4) if mask.any() else None
    return dict(speed_mae=mean(speed), accel_mae=mean(accel), stop_recall=mean(predicted, valid & active),
                false_stop_rate=mean(predicted, valid & ~active))


def jitter(x, state, bias=None):
    """Perturb perceived speed by a consistent bias per drive, preserving absolute targets."""
    change = torch.randn_like(state[:, :1, :1]) * 4 if bias is None else torch.full_like(state[..., :1], bias)
    change = torch.maximum(change, -30 * state[..., :1])
    x = x.float().clone()
    x[..., -Speed.extra] += change[..., 0] / 10
    x[..., -2] -= change[..., 0] / 5
    shifted = state.clone()
    shifted[..., :1] += change / 30
    return x, shifted, change


def biased_prediction(model, x, state, bias=None):
    """Express the shifted driver's prediction relative to the original label speed."""
    x, shifted, delta = jitter(x, state, bias)
    v, *other = model(x, shifted)
    return v + delta / 5, *other


def fit(rows, validation, root, epochs, variant):
    torch.manual_seed(41)
    device = rows[0][0].device
    model = Speed(rows[0][0].shape[-1], variant != "joint").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    all_data = batch(rows)
    x, state, y, control, baseline, valid = batch(validation)
    reference = metrics(baseline, y, valid)
    print("baseline", reference, flush=True)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        train = []
        for index in torch.randperm(len(rows), device=device).split(8):
            xx, ss, yy, cc, _, mask = (t[index] for t in all_data)
            pred = biased_prediction(model, xx, ss) if variant == "jitter" else model(xx, ss)
            objective = loss(pred, yy, cc, mask)
            opt.zero_grad()
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            train.append(objective.detach())
        model.eval()
        with torch.no_grad():
            result = model(x, state)
            score = float(loss(result, y, control, valid))
            row = dict(epoch=epoch, train=float(torch.stack(train).mean()), validation=score,
                       **metrics(combine(baseline, result), y, valid))
            if epoch % 5 == 0 or epoch == 1:
                print(row, flush=True)
            with (root / "speed.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            if score < best:
                best = score
                torch.save(model.state_dict(), root / "speed.pt")
                (root / "selected.json").write_text(json.dumps(row, indent=2))
    model.load_state_dict(torch.load(root / "speed.pt", map_location=device, weights_only=True))
    with torch.no_grad():
        pred = model(x, state)
        visual = pred[3].argmax(-1)
        truth = control[..., 0].long()
        counts = torch.bincount((truth * 5 + visual)[valid], minlength=25)
        biased = biased_prediction(model, x, state, bias=4)
        shift = (biased[0][..., -1] - pred[0][..., -1]) * 5
        report = dict(baseline=reference, selected=json.loads((root / "selected.json").read_text()),
                      forecast_shift_mps_at_plus_4=float(shift[valid].mean()),
                      traffic_confusion=counts.reshape(5, 5).tolist())
    return model.cpu().eval(), report

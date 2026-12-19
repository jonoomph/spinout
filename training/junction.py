"""Perception-only adaptation of the frozen dual-camera driver at straight junctions."""
import json
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import perception
from .sim import ROAD_HORIZON, SIZE


@torch.no_grad()
def lane_data(base, raw, rows):
    """Keep features in RAM, preserving both the original view and offset trials."""
    device = base.fit.device
    maps, targets, nearby = [], [], []
    for row in rows:
        with np.load(raw / f"{row['seed']}.npz") as data:
            a = np.concatenate((data["road"][:, -SIZE[1]:], data["shift_road"]))
            b = np.concatenate((data["wide"], data["shift_wide"]))
            targets.append(np.concatenate((data["lane"], data["shift_lane"])))
            ds = np.asarray(row["approaches"]) - data["station"][:, None]
            nearby.append(np.tile(((ds >= -35) & (ds <= 10)).any(1), 2))
        for i in range(0, len(a), 32):
            x, y = (torch.from_numpy(v[i:i+32]).to(device) for v in (a, b))
            maps.append(base.camera(x, y).half().cpu())
    return torch.cat(maps), torch.tensor(np.concatenate(targets), dtype=torch.float), torch.tensor(np.concatenate(nearby))


@torch.no_grad()
def lane_score(reader, data, device):
    x, y, near = data
    pred = torch.cat([reader(b.to(device))[0].cpu() for b in x.split(96)])
    error = (pred - y).abs()
    def mean(k, mask):
        return round(float(error[mask, k].nanmean()), 4) if mask.any() else None
    return dict(loss=float(perception.objective(pred, y, reader.scale.cpu())),
                frames=int(near.sum()), offset_m=mean(0, near), heading_deg=mean(1, near) * 18/np.pi if near.any() else None,
                center10_m=mean(7, near), center20_m=mean(9, near), outside10_m=mean(7, ~near))


def train_lanes(base, raw, splits, root, epochs=12):
    torch.manual_seed(41)
    device = base.fit.device
    reader = deepcopy(base.reader).requires_grad_(True).eval()
    opt = torch.optim.AdamW(reader.parameters(), lr=.0001)
    validation = lane_data(base, raw, splits["validation"])
    x, y, _ = lane_data(base, raw, splits["train"])
    history = [lane_score(reader, validation, device)]
    best = history[0]["loss"]
    weights = deepcopy(reader.state_dict())
    print("initial lanes", history[0], flush=True)
    for epoch in range(1, epochs+1):
        for idx in torch.randperm(len(y)).split(96):
            target = y[idx].to(device)
            pred, uncertainty = reader(x[idx].to(device))
            absolute = (pred.detach() - target).abs().nan_to_num()
            calibration = (((uncertainty - absolute) / reader.scale).square() * target.isfinite()).mean()
            loss = perception.objective(pred, target, reader.scale) + calibration
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(reader.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        score = lane_score(reader, validation, device)
        print("lanes", epoch, score, flush=True)
        history.append(score)
        if score["loss"] < best:
            best = score["loss"]
            weights = deepcopy(reader.state_dict())
    del x, y, validation
    reader.load_state_dict(weights)
    torch.save(reader.state_dict(), root / "lanes.pt")
    test = lane_data(base, raw, splits["test"])
    report = dict(history=history, selected=int(np.argmin([h["loss"] for h in history])),
                  baseline=lane_score(base.reader, test, device), candidate=lane_score(reader, test, device))
    (root / "lanes.json").write_text(json.dumps(report, indent=2))
    return reader


def split_roads(root):
    rows = [json.loads(line) for line in (root / "roads.jsonl").read_text().splitlines()]
    valid = [r for r in rows if r["accepted"]]
    if len(set(r["geometry"] for r in valid)) != len(valid):
        raise ValueError("Repeated road geometry")
    splits = {name: [r for r in valid if r["split"] == name] for name in ("train", "validation", "test")}
    if not all(splits.values()):
        raise ValueError("Empty split")
    return splits


# Stack both camera frames without resizing. The narrow image includes the unused
# 96 rows above the original lane crop. Locations are encoded per camera.
ROAD_H = 2 * (SIZE[1] - ROAD_HORIZON)
STRIDE = 8
COLS = SIZE[0] // STRIDE
CELLS = ROAD_H // STRIDE * COLS
GRID = (ROAD_H + SIZE[1]) // STRIDE * COLS


def controls(raw, rows):
    images, kinds, marks, ranges, paired = [], [], [], [], []
    for row in rows:
        with np.load(raw / f"{row['seed']}.npz") as data:
            kinds.append(data["kind"])
            marks.append(data["marks"])
            ranges.append(data["distance"])
            images.append(np.concatenate((data["road"], data["wide"]), 1))
            paired.append(np.zeros(len(kinds[-1]), bool))
            if "index" in data:
                idx = data["index"]
                kinds.append(data["phase_kind"])
                points = data["marks"][idx]
                points[:, 0] = data["phase_marks"]
                marks.append(points)
                ranges.append(data["distance"][idx])
                images.append(np.concatenate((data["phase_road"], data["phase_wide"]), 1))
                paired.append(np.ones(len(idx), bool))
    return tuple(torch.from_numpy(np.concatenate(v)) for v in (images, kinds, marks, ranges, paired))


def locations(points, cropped=False):
    """[batch, object, camera] cell index or -1 if the center is outside this view."""
    x, y = points.unbind(-1)
    y0 = ROAD_H - SIZE[1] if cropped else 0
    visible = ((x >= 0) & (x < SIZE[0]) & (y >= y.new_tensor([y0, 0])) &
               (y < y.new_tensor([ROAD_H, SIZE[1]])))
    cells = y.long() // STRIDE * COLS + x.long() // STRIDE
    return cells.masked_fill(~visible, -1)


class Detector(nn.Module):
    """Find the lit lamp, sign face and painted line before pooling away small details."""
    def __init__(self, cropped=False):
        super().__init__()
        self.cropped = cropped
        def block(cin, cout, stride=1):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
                                 nn.BatchNorm2d(cout), nn.SiLU())
        self.stem = nn.Sequential(nn.PixelUnshuffle(4), block(48, 32, 2), block(32, 32))
        h = (ROAD_H + SIZE[1]) // STRIDE
        y, x = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, COLS), indexing="ij")
        self.register_buffer("xy", torch.stack([x, y])[None])
        self.read = nn.Sequential(block(34, 32), block(32, 32), nn.Conv2d(32, 6, 1))

    def forward(self, images):
        x = images.permute(0, 3, 1, 2).float() / 127.5 - 1.
        if self.cropped:
            x = F.pad(x[:, :, ROAD_H-SIZE[1]:], (0, 0, ROAD_H-SIZE[1], 0))
        z = self.stem(x)
        out = self.read(torch.cat((z, self.xy.expand(len(x), -1, -1, -1)), 1)).float().flatten(2)
        # Four control classes, one paint location and log distance at that location.
        return out[:, :5] - 8, out[:, 5]


def detection_loss(pred, kind, cells, distance):
    scores, ranges = pred
    total = 0.
    for j, region in enumerate((slice(None, CELLS), slice(CELLS, None))):
        local = scores[:, :, region]
        sign, line = cells[:, :, j].unbind(1)
        def classify(logits, index):
            logits = F.pad(logits.flatten(1), (1, 0))
            return F.cross_entropy(logits, index + 1)
        index = sign + (kind - 1) * local.size(2)
        total = total + classify(local[:, :4], index.masked_fill(sign < 0, -1))
        total = total + classify(local[:, 4], line)
        estimate = ranges[:, region].gather(1, line.clamp_min(0)[:, None])[:, 0]
        diff = F.smooth_l1_loss(estimate, torch.log1p(distance.clamp_min(0)), beta=.2, reduction="none")
        total = total + (diff * (line >= 0)).mean()
    return total


def decode(pred):
    scores, ranges = pred
    score, idx = scores[:, :4].flatten(1).max(1)
    kind = idx // GRID + 1
    line_score, line = scores[:, 4].max(1)
    distance = torch.exp(ranges.gather(1, line[:, None])[:, 0].clamp(0., 4.2)) - 1.
    return kind, score, idx % GRID, line_score, line, distance


def pixel_error(cell, points):
    wide = cell >= CELLS
    local = cell - wide.long() * CELLS
    xy = torch.stack((local % COLS, local // COLS), 1) * STRIDE + STRIDE / 2
    index = torch.arange(len(cell), device=cell.device), wide.long()
    visible = locations(points)[index] >= 0
    error = torch.linalg.vector_norm(xy - points[index], dim=1)
    return error.masked_fill(~visible, torch.inf)


@torch.no_grad()
def predict(model, images, device):
    model.eval()
    outputs = [decode(model(x.to(device))) for x in images.split(48)]
    return tuple(torch.cat(col).cpu() for col in zip(*outputs))


def evaluate_controls(outputs, data, thresholds=None):
    _, kind, marks, distance, paired = data
    guess, conf, cell, line_conf, line, metres = outputs
    truth = (locations(marks) >= 0).any(2)
    control = truth[:, 0]
    paint = truth[:, 1]
    sign_ok = (guess == kind) & (pixel_error(cell, marks[:, 0]) <= 8) & control
    line_ok = (pixel_error(line, marks[:, 1]) <= 8) & paint

    def f1(detected, correct, labelled):
        return 2 * int((detected & correct).sum()) / max(1, int(detected.sum() + labelled.sum()))

    def choose(score, correct, labelled):
        return max(range(-12, 13), key=lambda t: f1(score >= t, correct, labelled))

    if thresholds is None:
        thresholds = [choose(conf, sign_ok, control), choose(line_conf, line_ok, paint)]
    found = conf >= thresholds[0]
    located = line_conf >= thresholds[1]
    matches = located & line_ok
    def rate(event, where):
        return round(float(event[where].float().mean()), 4) if where.any() else None
    def metrics(mask):
        classified = guess.masked_fill(~found, 0)
        matrix = torch.bincount((kind * 5 + classified)[mask], minlength=25).reshape(5, 5)
        return dict(frames=int(mask.sum()), confusion=matrix.tolist(),
                    sign=rate(found & sign_ok, mask & (kind == 1)),
                    light=rate(found & sign_ok, mask & (kind >= 2)),
                    false_control=rate(found, mask & ~control),
                    control_f1=f1(found & mask, sign_ok, control & mask),
                    line_f1=f1(located & mask, line_ok, paint & mask),
                    line_recall=rate(matches, mask & paint),
                    line_mae_m=rate((distance - metres).abs(), mask & matches))
    total = metrics(torch.ones_like(control))
    total.update(thresholds=thresholds, original=metrics(~paired), alternate=metrics(paired))
    return total


def train_controls(raw, splits, root, device, cropped=False, epochs=12):
    torch.manual_seed(72)
    model = Detector(cropped).to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    validation = controls(raw, splits["validation"])
    images, kinds, marks, distances, _ = controls(raw, splits["train"])
    cells = locations(marks, cropped)
    name = "crop" if cropped else "full"
    best = -1
    history = []
    for epoch in range(1, epochs+1):
        model.train()
        for idx in torch.randperm(len(images)).split(48):
            x, k, c, d = [v[idx].to(device) for v in (images, kinds, cells, distances)]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                output = model(x)
            loss = detection_loss(output, k, c, d.float())
            opt.zero_grad()
            loss.backward()
            opt.step()
        scores = evaluate_controls(predict(model, validation[0], device), validation)
        quality = scores["control_f1"] + scores["line_f1"]
        history.append(scores)
        print(name, epoch, scores["thresholds"], scores["sign"], scores["light"], scores["line_f1"], flush=True)
        if quality > best:
            best, selected = quality, epoch
            weights = deepcopy(model.state_dict())
    del images, validation
    model.load_state_dict(weights)
    thresholds = history[selected-1]["thresholds"]
    torch.save(dict(weights=weights, thresholds=thresholds), root / f"{name}.pt")
    test = controls(raw, splits["test"])
    report = evaluate_controls(predict(model, test[0], device), test, thresholds)
    (root / f"{name}.json").write_text(json.dumps(dict(history=history, selected=selected, test=report), indent=2))
    return model, thresholds


def load_detector(folder, device, cropped=False):
    saved = torch.load(folder / ("crop.pt" if cropped else "full.pt"), weights_only=True, map_location="cpu")
    detector = Detector(cropped)
    detector.load_state_dict(saved["weights"])
    return detector.eval().to(device), saved["thresholds"]


def point(cell):
    wide = cell >= CELLS
    local = cell - wide.long() * CELLS
    return torch.stack((wide.long(), (local % COLS)*STRIDE + STRIDE//2,
                        (local // COLS)*STRIDE + STRIDE//2), 1).float()


class JunctionDriver(nn.Module):
    """Only the lane driver supplies PID inputs. Object detections are for display."""
    def __init__(self, base, detector, thresholds):
        super().__init__()
        self.base, self.detector, self.thresholds = base, detector, thresholds

    def forward(self, road, wide, scalars, memory):
        drive = self.base(road[:, -SIZE[1]:], wide, scalars, memory)
        kind, conf, sign, line_conf, line, metres = decode(self.detector(torch.cat((road, wide), 1)))
        kind = kind.masked_fill(conf < self.thresholds[0], 0)
        metres = metres.masked_fill(line_conf < self.thresholds[1], -1)
        objects = torch.cat((kind[:, None].float(), point(sign), metres[:, None], point(line)), 1)
        return *drive, objects


def export_driver(base, root, sample, name="junction"):
    from .speed import verify

    detector, thresholds = load_detector(root, "cpu")
    model = JunctionDriver(base.cpu(), detector, thresholds).eval()
    image = torch.zeros(1, ROAD_H, SIZE[0], 3, dtype=torch.uint8)
    path = root / f"{name}.onnx"
    torch.onnx.export(model, (image, image[:, -SIZE[1]:].clone(), torch.zeros(1, 3),
                              torch.zeros(1, base.state_width + base.lane_memory.width)),
                      str(path), external_data=False, input_names=["road", "wide", "scalars", "memory"],
                      output_names=["distance_plan", "next_memory", "lanes", "lane_error", "objects"])
    return verify(model, path, sample)


def evaluate_jumps(root, raw, rows, device):
    data = controls(raw, [r for r in rows if r["frames"]])
    scores = {}
    for name in ("crop", "full"):
        model, thresholds = load_detector(root, device, name == "crop")
        scores[name] = evaluate_controls(predict(model, data[0], device), data, thresholds)["original"]
    (root / "jump-scores.json").write_text(json.dumps(scores, indent=2))
    return scores

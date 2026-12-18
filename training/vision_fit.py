"""Cache the frozen part of each camera and train on intact episodes."""

import json
import random

import torch
from torch import nn
import torch.nn.functional as F

from .episode import DrivingModel, Policy, export_stream, imitation
from .plan import ROAD_SCALE
from .recovery import BASE
from .vision_trial import OUT

CAMERAS = "training/runs/probe/turns/base/base.pt"
N = len(ROAD_SCALE)


def split_camera(net):
    blocks = list(net.trunk_output[-1].children())
    prefix = nn.Sequential(net.stem, *list(net.trunk_output.children())[:-1], *blocks[:-1])
    return prefix.eval(), nn.Sequential(blocks[-1], net.avgpool, nn.Flatten(1), net.fc).eval()


def encode(tails, maps, scalars):
    parts = []
    for tail, feature in zip(tails, maps):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=feature.is_cuda):
            parts.append(tail(feature).float())
    return torch.cat([*parts, scalars], dim=-1)


@torch.no_grad()
def cache(encoder, episodes, device):
    pairs = [split_camera(net) for net in (encoder.road, encoder.wide)]
    for episode in episodes:
        images = torch.from_numpy(episode.pop("images"))
        maps = []
        for i, (prefix, _) in enumerate(pairs):
            chunks = []
            for chunk in images[:, i].split(32):
                pixels = chunk.to(device).permute(0, 3, 1, 2).float()
                value = prefix((pixels - encoder.mean) / encoder.std)
                chunks.append(value.bfloat16() if device.type == "cuda" else value)
            maps.append(torch.cat(chunks))
        episode["maps"] = maps
        episode["x"] = torch.from_numpy(episode["x"]).to(device)
        episode["y"] = torch.from_numpy(episode["y"]).to(device)
        episode["frozen"] = encode([tail for _, tail in pairs], maps, episode["x"])


def batch(group, tails):
    # Group only equal-length episodes so each starts with zero memory.
    labels = torch.stack([e["y"] for e in group])
    if tails is None:
        return torch.stack([e["frozen"] for e in group]), labels
    maps = [torch.cat([e["maps"][i] for e in group]) for i in range(2)]
    x = encode(tails, maps, torch.cat([e["x"] for e in group]))
    return x.reshape(len(group), labels.shape[1], -1), labels


def objective(raw, y, geometry):
    if not geometry:
        return imitation(raw, y[..., :-N])
    labels = y[..., -N:] / y.new_tensor(ROAD_SCALE)
    valid = labels.isfinite()
    extra = F.smooth_l1_loss(raw[..., -N:][valid], labels[valid], beta=.1)
    return imitation(raw[..., :-N], y[..., :-N]) + .5 * extra


@torch.no_grad()
def errors(policy, tails, episodes):
    diffs = []
    for episode in episodes:
        x, y = batch([episode], tails)
        pred = policy.eval()(x)[0][..., -N:] * x.new_tensor(ROAD_SCALE)
        diffs.append((pred - y[..., -N:]).abs())
    delta = torch.cat(diffs)
    return {key: dict(offset_m=float(d[..., 0].nanmean()), heading_deg=float(d[..., 1].rad2deg().nanmean()),
                      curvature_per_m=float(d[..., 2:].nanmean()))
            for key, d in (("all", delta), ("first_second", delta[:, :10]))}


def train(anchors, recoveries, validation):
    if not anchors or not recoveries or not validation:
        raise ValueError("Missing anchors, recoveries or validation episodes")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = DrivingModel(pretrained=False)
    encoder.load_state_dict(torch.load(CAMERAS, map_location="cpu", weights_only=True))
    encoder.to(device).eval().requires_grad_(False)
    cache(encoder, anchors + recoveries + validation, device)
    print("Cached", len(anchors), len(recoveries), len(validation), flush=True)
    results = {}
    for name in ("control", "geometry", "tuned"):
        torch.manual_seed(41)
        rng = random.Random(41)
        geometry = name != "control"
        policy = Policy(planning=True, geometry=geometry)
        weights = torch.load(BASE.with_suffix(".pt"), map_location="cpu", weights_only=True)
        missing, unexpected = policy.load_state_dict(weights, strict=False)
        if unexpected or set(missing) != ({"geometry.weight", "geometry.bias"} if geometry else set()):
            raise ValueError("Unexpected starting weights")
        policy.to(device)
        groups = [dict(params=policy.parameters(), lr=.0002)]
        tails = None
        if name == "tuned":
            tails = nn.ModuleList([split_camera(net)[1] for net in (encoder.road, encoder.wide)])
            tails.requires_grad_(True).eval()  # Keep batch normalization statistics fixed.
            groups.append(dict(params=tails.parameters(), lr=.00002))
        opt = torch.optim.AdamW(groups)
        results[name] = {}
        for step in range(1, 401):
            opt.zero_grad()
            policy.train()
            for group in ([rng.choice(anchors)], rng.sample(recoveries, 5)):
                x, y = batch(group, tails)
                loss = objective(policy(x)[0], y, geometry)
                (loss * .5).backward()
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]],
                                           1., error_if_nonfinite=True)
            opt.step()
            if step % 100 == 0:
                if geometry:
                    results[name][step] = errors(policy, tails, validation)
                print(name, step, results[name].get(step), flush=True)
        torch.save(policy.state_dict(), OUT / f"{name}.pt")
        if tails is not None:
            torch.save(encoder.state_dict(), OUT / "tuned-encoder.pt")
        (OUT / "errors.json").write_text(json.dumps(results, indent=2))
        export_stream(OUT / f"{name}.onnx", encoder, policy)
        encoder.to(device)

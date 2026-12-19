"""Compare pose and motion supervision directly on the spatial camera network."""
import argparse
import json

import numpy as np
import torch

from .motion_data import CACHE, VALIDATION
from .motion_fit import VISION, batches, errors, objective
from .near_field import Near, export, spatial_loss
from .road_scale import TRAIN
from .signal_check import OUT


def load(model, device, extra):
    episodes = []
    for manifest in ("manifest", extra):
        for row in json.loads((CACHE / f"{manifest}.json").read_text()):
            if row["accepted"]:
                with np.load(CACHE / f"{row['key']}.npz") as data:
                    wide = torch.from_numpy(data["wide"]).to(device)
                    pixels = torch.cat([model.pixels(b) for b in wide.split(64)])
                    episodes.append((row["seed"], pixels, torch.from_numpy(data["pose"]).to(device)))
    return episodes


def fit(model, groups, motion, steps=300):
    rng = np.random.default_rng(41)
    # Keep normalization fixed. Each update sees a whole correlated drive.
    model.eval()
    opt = torch.optim.AdamW(model.parameters(), lr=.0003)
    for i in range(steps):
        x, target = groups[i % len(groups)]
        j = rng.integers(len(x))
        opt.zero_grad()
        logits = model.net(x[j])
        pred = model.pose(logits)
        loss = spatial_loss(logits, target[j], model.bins)
        loss += objective(pred[None], target[j:j + 1], motion)
        loss.backward()
        opt.step()


@torch.no_grad()
def score(model, groups):
    results = {}
    for images, y in groups:
        pred = torch.stack([model.pose(model.net(row)) for row in images])
        results[images.size(1)] = errors(pred, y)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", action="store_true")
    args = parser.parse_args()
    extra = "student" if args.student else "push"
    modes = ("motion",) if args.student else ("pose", "motion")
    suffix = "student" if args.student else "tuned"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Near(VISION).to(device).eval()
    episodes = load(model, device, extra)
    train, validation = [batches(episodes, seeds, device) for seeds in (TRAIN, VALIDATION)]
    del episodes
    weights = torch.load(OUT / f"{VISION}.pt", weights_only=True, map_location="cpu")
    for mode in ("base", *modes):
        model.load_state_dict(weights)
        name = f"ground-contrast-spatial-{mode}-{suffix}"
        if mode != "base":
            fit(model, train, mode == "motion")
            torch.save(model.state_dict(), OUT / f"{name}.pt")
        results = score(model, validation)
        print(mode, results, flush=True)
        (CACHE / f"vision-{suffix}-{mode}.json").write_text(json.dumps(results, indent=2))
    for mode in reversed(modes):
        export(f"ground-contrast-spatial-{mode}-{suffix}", "pose")

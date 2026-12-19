"""Continue the dual-camera lane reader as independent simulator workers generate roads."""
import argparse
import json
import shutil
import time
from pathlib import Path

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from .perception import History, LaneReader, backbone, export, objective, weights
from .perception_roads import manifest
from .temporal import make_memory, measure, track


def feature(root, seed):
    return root / "features" / f"{seed}.pt"


@torch.no_grad()
def prepare(root, device):
    (root / "features").mkdir(exist_ok=True)
    camera = backbone()[0].eval().to(device)
    while True:
        done = (root / "done").exists()
        pending = [r for r in manifest(root) if not feature(root, r["seed"]).exists()]
        for row in pending:
            if shutil.disk_usage(root).free < 50 * 2**30:
                raise RuntimeError("Not enough space for more cached roads")
            seed = row["seed"]
            path = root / "raw" / f"{seed}.npz"
            with np.load(path) as data:
                road, wide = [torch.from_numpy(data[key]) for key in ("road", "wide")]
                n = int(data["continuous"])
                target = torch.from_numpy(np.column_stack((data["pose"], data["geometry"].reshape(len(road), -1))))
                sensors = torch.from_numpy(data["state"][:n])
            maps = torch.cat([camera(a.to(device), b.to(device)).half().cpu()
                              for a, b in zip(road.split(32), wide.split(32))])
            if not maps.isfinite().all() or not target[:, :2].isfinite().all():
                raise ValueError(f"Nonfinite pose or image features on {seed}")
            dest = feature(root, seed)
            torch.save(dict(maps=maps, target=target, state=sensors), dest.with_suffix(".tmp"))
            dest.with_suffix(".tmp").replace(dest)
            # Only remove this run's transient camera data after a successful cache write.
            path.unlink()
            print(time.strftime("%T"), "encoded", seed, flush=True)
        if done:
            return
        if not pending:
            time.sleep(2)


def read(root, seed):
    return torch.load(feature(root, seed), map_location="cpu", weights_only=True, mmap=True)


def reader_loss(reader, pred, target):
    """Robust pose and center/edge losses. Heading is scaled to its effect 10 m ahead."""
    return objective(pred, target, reader.scale)


@torch.no_grad()
def evaluate(reader, history, root, seeds, device):
    reader.eval()
    rows = []
    for seed in seeds:
        data = read(root, seed)
        x, y, state = [data[k].to(device) for k in ("maps", "target", "state")]
        n = len(state)
        pred = torch.cat([reader(batch)[0] for batch in x.split(96)])
        loss = float(reader_loss(reader, pred, y))
        corrected, _ = history(pred[None, :n], state[None])
        plan = track(corrected[0], state, "pose")
        metrics = measure(plan.cpu(), y[:n].cpu(), state.cpu())
        shifted = (pred[n:] - y[n:]).abs().nanmean(0)
        rows.append(dict(seed=seed, loss=loss, shift_m=float(shifted[0]), **metrics))
    avg = {key: float(np.mean([r[key] for r in rows])) for key in rows[0] if key != "seed"}
    if not np.isfinite(avg["loss"]):
        raise ValueError("Non-finite evaluation")
    return dict(mean=avg, roads=rows)


class RoadBatches(IterableDataset):
    """Shuffle the spatial reader examples on device. The GRU never sees shuffled history."""
    def __init__(self, root, seeds, device):
        rows = [read(root, seed) for seed in seeds]
        self.x, self.y = [torch.cat([r[k] for r in rows]).to(device) for k in ("maps", "target")]

    def __iter__(self):
        for idx in torch.randperm(len(self.y), device=self.y.device).split(96):
            yield self.x[idx], self.y[idx]


class TuneReader(L.LightningModule):
    def __init__(self, reader, optimizer):
        super().__init__()
        self.reader = reader
        self.optimizer = optimizer

    def configure_optimizers(self):
        return self.optimizer

    def training_step(self, batch, batch_idx):
        # Retain pretrained running statistics across correlated groups of roads.
        self.reader.eval()
        x, target = batch
        pred, uncertainty = self.reader(x)
        absolute = (pred.detach() - target).abs().nan_to_num()
        calibration = (((uncertainty - absolute) / self.reader.scale).square() * target.isfinite()).mean()
        return reader_loss(self.reader, pred, target) + calibration

    def configure_gradient_clipping(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        torch.nn.utils.clip_grad_norm_(self.reader.parameters(), 1., error_if_nonfinite=True)


def update(reader, optimizer, root, seeds, device, repeats):
    batches = RoadBatches(root, seeds, device)
    loader = DataLoader(batches, batch_size=None, generator=torch.Generator())
    trainer = L.Trainer(accelerator=device, devices=1, max_epochs=repeats, logger=False,
                        enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False)
    trainer.fit(TuneReader(reader, optimizer), loader)
    # A Trainer can retain its loader until the next garbage collection.
    del batches.x, batches.y
    reader.to(device)
    return trainer.global_step


def best_checkpoint(record):
    return min(record, key=lambda r: r["validation"]["loss"])


def plateau(record):
    current = record[-1]
    return current["rounds"] >= 4 and current["checkpoint"] - best_checkpoint(record)["checkpoint"] >= 4


def split_seeds(root, split):
    return [r["seed"] for r in manifest(root) if r["split"] == split and feature(root, r["seed"]).exists()]


def train(root, device, until, resume=False):
    torch.manual_seed(41)
    rng = np.random.default_rng(41)
    reader = weights(LaneReader(), "frame", device)
    history = weights(History(), "returns", device)
    optimizer = torch.optim.AdamW(reader.parameters(), lr=.00025)
    metrics_path = root / "metrics.jsonl"
    steps, rounds, seen, record = 0, 0, [], []
    if resume:
        record = [json.loads(line) for line in metrics_path.read_text().splitlines()]
        checkpoint = torch.load(root / record[-1]["file"], weights_only=True, map_location="cpu")
        reader.load_state_dict(checkpoint["reader"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        rng.bit_generator.state = checkpoint["rng"]
        if device == "cuda":
            torch.cuda.set_rng_state(checkpoint["torch_rng"])
        else:
            torch.set_rng_state(checkpoint["torch_rng"])
        steps, rounds, seen = checkpoint["steps"], checkpoint["rounds"], checkpoint["seeds"]
    elif metrics_path.exists():
        raise ValueError("Use --resume or a new run directory")

    def save():
        number = len(record)
        name = f"reader-{number:03}.pt"
        train_score = evaluate(reader, history, root, anchor, device)
        val_score = evaluate(reader, history, root, validation, device)
        torch.save(dict(reader=reader.state_dict(), optimizer=optimizer.state_dict(), seeds=seen,
                        rounds=rounds, steps=steps, rng=rng.bit_generator.state,
                        torch_rng=torch.cuda.get_rng_state() if device == "cuda" else torch.get_rng_state()),
                   root / name)
        report = dict(checkpoint=number, file=name, steps=steps, roads=len(seen), rounds=rounds,
                      lr=optimizer.param_groups[0]["lr"], time=time.time(),
                      train=train_score["mean"], validation=val_score["mean"])
        (root / f"scores-{number:03}.json").write_text(json.dumps(dict(train=train_score, validation=val_score)))
        with metrics_path.open("a") as stream:
            stream.write(json.dumps(report) + "\n")
        record.append(report)
        best = best_checkpoint(record)
        temp = root / "best.tmp"
        temp.write_text(json.dumps(best, indent=2))
        temp.replace(root / "best.json")
        print(time.strftime("%T"), number, len(seen), steps, "train", round(report["train"]["loss"], 5),
              "validation", round(report["validation"]["loss"], 5), "best", best["checkpoint"], flush=True)

    while time.time() < until:
        validation = split_seeds(root, "validation")[:15]
        anchor = split_seeds(root, "train")[:10]
        if len(validation) == 15 and len(anchor) == 10:
            break
        if (root / "encoded").exists():
            raise ValueError("Too few training or validation roads")
        time.sleep(3)
    else:
        return
    if not record:
        save()
    while time.time() < until and not (root / "pause").exists():
        available = split_seeds(root, "train")
        new = [seed for seed in available if seed not in seen]
        finished = (root / "encoded").exists()
        if new and (len(new) >= 5 or finished):
            group = new[:5]
            if len(seen) >= 10:
                # Rehearse earlier roads alongside each set of fresh views.
                group += rng.choice(seen, 2, replace=False).tolist()
            steps += update(reader, optimizer, root, group, device, repeats=4)
            seen.extend(new[:5])
            if len(seen) in (10, 25, 50) or len(seen) % 50 == 0 or (finished and len(new) <= 5):
                save()
            continue
        if not finished:
            time.sleep(2)
            continue
        if record[-1]["roads"] != len(seen):
            save()
        best = best_checkpoint(record)
        stale = record[-1]["checkpoint"] - best["checkpoint"]
        if plateau(record):
            print("Validation plateau", flush=True)
            break
        optimizer.param_groups[0]["lr"] = .0001 if stale < 2 else .000035
        order = rng.permutation(seen).tolist()
        for i in range(0, len(order), 6):
            if time.time() >= until or (root / "pause").exists():
                break
            steps += update(reader, optimizer, root, order[i:i+6], device, repeats=1)
        else:
            rounds += 1
        save()
    if record[-1]["steps"] != steps:
        save()


def load_reader(root, number):
    checkpoint = torch.load(root / f"reader-{number:03}.pt", weights_only=True, map_location="cpu")
    return checkpoint["reader"]


def test(root, device):
    best = json.loads((root / "best.json").read_text())["checkpoint"]
    seeds = split_seeds(root, "test")[:15]
    if len(seeds) < 15:
        raise ValueError("Test roads are incomplete")
    reader = LaneReader().to(device)
    history = weights(History(), "returns", device)
    for number in dict.fromkeys((0, best)):
        reader.load_state_dict(load_reader(root, number))
        scores = evaluate(reader, history, root, seeds, device)
        (root / f"test-{number:03}.json").write_text(json.dumps(scores, indent=2))
        print(number, scores["mean"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=["prepare", "train", "export", "test"])
    parser.add_argument("--checkpoint", type=int, help="Checkpoint to export (default lowest validation loss)")
    parser.add_argument("--until", type=float)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.action == "prepare":
        prepare(args.root, device)
        (args.root / "encoded").touch()
    elif args.action == "export":
        number = args.checkpoint
        if number is None:
            number = json.loads((args.root / "best.json").read_text())["checkpoint"]
        print(export("returns", lane_memory=make_memory("pose", "cpu"),
                     name=f"{args.root.name}-{number:03}", reader_state=load_reader(args.root, number)))
    elif args.action == "test":
        test(args.root, device)
    elif args.until:
        train(args.root, device, args.until, args.resume)
    else:
        parser.error("Training needs a Unix time for --until")

"""Smoke test of the whole loop: memorize a few drives, then drive them.

    training/.venv/bin/python -m training.memorize --seeds 0-9 --seconds 40

1. The expert drives each seed on empty roads; the moments are kept in memory.
2. A model learns them by heart (Lightning, on the GPU).
3. It is written as an ONNX file, and checked to give what the trained model gives.
4. The ONNX file drives the same seeds, and the drives are compared with the expert's.
5. With ``--rounds``: the model drives again, the expert taking over wherever it goes wrong;
   those moments are added, it trains on, and drives on its own again, so many times.

Closed-loop drives expose errors that training loss misses, including drift into
states the expert rarely visited. They do not measure generalization to new roads.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .sim import expert_drive, expert_report, model_drive, run_many


def seeds_of(text: str) -> list:
    out = []
    for part in text.split(","):
        first, _, last = part.strip().partition("-")
        out.extend(range(int(first), int(last or first) + 1))
    return out


def gather(seeds: list, seconds: float, workers: int, place_every: float = 0.0) -> tuple:
    """The expert's drives, stacked; and how each went."""
    drives = run_many(expert_drive, [(seed, seconds, None, place_every) for seed in seeds], workers)
    reports = [d.pop("report") for d in drives]
    data = {k: np.concatenate([d[k] for d in drives]) for k in drives[0]}
    return data, reports


def train(data: dict, epochs: int, batch: int, lr: float, out: Path, model=None, *, steps: int = 1):
    """Fit ``model`` (a new one if None) to ``data`` for ``epochs``; the model."""
    import lightning as L
    import torch
    from torch.utils.data import DataLoader, Dataset

    from .model import DrivingModel, loss

    if len(data["steer"]) < batch:
        raise ValueError("Need at least one full batch. Reduce --batch or collect more frames.")
    if batch % steps or len(data["steer"]) % steps:
        raise ValueError("Batch and data lengths must be multiples of sequence length")

    class Moments(Dataset):
        def __len__(self):
            return len(data["steer"]) // steps

        def __getitem__(self, i):
            i = slice(i * steps, (i + 1) * steps)
            return tuple(data[k][i] for k in ("road", "wide", "scalars", "steer", "accel", "stop"))

    class Learner(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.model = model if model is not None else DrivingModel()

        def training_step(self, b, _):
            road, wide, scalars, steer, accel, stop = (v.flatten(0, 1) for v in b)
            prediction = self.model(road, wide, scalars, steps=steps)
            parts = loss(prediction[0] if self.model.memory_size else prediction, steer, accel, stop)
            self.log_dict({f"loss/{k}": v for k, v in parts.items()}, on_step=False, on_epoch=True, prog_bar=True)
            return parts["total"]

        def configure_optimizers(self):
            return torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=0.01)

    torch.set_float32_matmul_precision("high")
    loader = DataLoader(Moments(), batch_size=batch // steps, shuffle=True, num_workers=4, pin_memory=True,
                        persistent_workers=True, drop_last=True)
    learner = Learner()
    learner.model.train()               # (an export leaves it in eval mode: batch norm would not learn)
    trainer = L.Trainer(max_epochs=epochs, accelerator="gpu", devices=1, precision="bf16-mixed",
                        logger=L.pytorch.loggers.CSVLogger(str(out), name="log"), enable_checkpointing=False,
                        log_every_n_steps=10)
    trainer.fit(learner, loader)
    return learner.model


def predict(model, data: dict, batch: int = 128) -> np.ndarray:
    import torch

    model = model.eval().cuda()
    outs = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(data["steer"]), batch):
            t = [torch.from_numpy(data[k][i:i + batch]).cuda() for k in ("road", "wide", "scalars")]
            outs.append(model(*t).float().cpu().numpy())
    return np.concatenate(outs)


def fit_report(out: np.ndarray, data: dict) -> dict:
    """How well the model has learnt the moments it was shown."""
    ok = np.isfinite(data["steer"]) & np.isfinite(data["accel"])
    predicted_stop = out[:, 4] > 0
    stopped = data["stop"].astype(bool)
    return {
        "stop_examples": int(stopped.sum()),
        "missed_stops": int((stopped & ~predicted_stop).sum()),
        "false_stops": int((~stopped & predicted_stop).sum()),
        "moments": int(len(ok)), "labelled": int(ok.sum()),
        "steer_mae": round(float(np.abs(out[ok, 0] - data["steer"][ok]).mean()), 4),
        "steer_label_mean_abs": round(float(np.abs(data["steer"][ok]).mean()), 4),
        "accel_mae": round(float(np.abs(out[ok, 2] - data["accel"][ok]).mean()), 4),
        "accel_label_mean_abs": round(float(np.abs(data["accel"][ok]).mean()), 4),
        "stop_accuracy": round(float((predicted_stop == stopped).mean()), 4),
        "stop_share": round(float(data["stop"].mean()), 4),
    }


def check_onnx(path: Path, model, data: dict) -> float:
    """The largest difference between the ONNX file and the trained model, on a few moments."""
    import onnxruntime as ort
    import torch

    pick = np.linspace(0, len(data["steer"]) - 1, 16).astype(int)
    inputs = {k: data[k][pick] for k in ("road", "wide", "scalars")}
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = session.run(None, inputs)[0]
    model = model.eval().float().cpu()
    with torch.no_grad():
        want = model(*(torch.from_numpy(inputs[k]) for k in ("road", "wide", "scalars"))).numpy()
    return float(np.abs(got - want).max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seeds", type=seeds_of, default=seeds_of("0-9"))
    parser.add_argument("--seconds", type=float, default=40.0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--place-every", type=float, default=0.0,
                        help="put the car off its line this often [s] while the expert drives (0: never)")
    parser.add_argument("--rounds", type=int, default=0, help="rounds of the expert taking over where the model goes wrong")
    parser.add_argument("--round-epochs", type=int, default=10)
    parser.add_argument("--stalled-seconds", type=float, default=0.0,
                        help="during assisted rounds, ask the expert to check standstills this long (0 disables)")
    parser.add_argument("--takeover", type=float, nargs=3, default=(0.6, 6.0, 3.0),
                        help="metres off, degrees off, seconds the expert then drives")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("training/runs/memorize"))
    parser.add_argument("--mode", default="full", help="with --drive: full, steer (the expert works the pedals) or pedals")
    parser.add_argument("--drive", type=Path, default=None, help="only let this ONNX file drive the seeds, beside the expert")
    args = parser.parse_args()
    if args.drive is not None:
        experts = run_many(expert_report, [(seed, args.seconds) for seed in args.seeds], args.workers)
        models = run_many(model_drive, [(str(args.drive.resolve()), seed, args.seconds, None, args.mode)
                                        for seed in args.seeds], args.workers)
        table(experts, models)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    summary: dict = {"args": {k: str(v) for k, v in vars(args).items()}}
    clock = time.time()

    data, experts = gather(args.seeds, args.seconds, args.workers, args.place_every)
    print("placed:", [(e["seed"], e["placed"], e["not_placed"]) for e in experts], flush=True)
    summary["expert"] = experts
    summary["gather_s"] = round(time.time() - clock, 1)
    print(f"expert drives: {len(data['steer'])} moments in {summary['gather_s']} s", flush=True)

    clock = time.time()
    model = train(data, args.epochs, args.batch, args.lr, args.out)
    summary["train_s"] = round(time.time() - clock, 1)
    summary["fit"] = fit_report(predict(model, data), data)
    print("fit:", summary["fit"], flush=True)

    from .model import export

    path = args.out / "model-0.onnx"
    export(model, str(path))
    summary["onnx_max_diff"] = check_onnx(path, model, data)
    print("onnx against torch, largest difference:", summary["onnx_max_diff"], flush=True)

    # The expert on the same seeds, left alone: what the model is compared with.
    experts = summary["expert_alone"] = run_many(expert_report, [(seed, args.seconds) for seed in args.seeds], args.workers)
    summary["rounds"] = []
    for r in range(args.rounds + 1):
        path = args.out / f"model-{r}.onnx"
        if r:
            export(model, str(path))
        alone = run_many(model_drive, [(str(path.resolve()), seed, args.seconds) for seed in args.seeds], args.workers)
        row = {"round": r, "moments": int(len(data["steer"])), "alone": alone,
               "crashes": sum(1 for m in alone if m["ended"] == "crash"), "metres": round(sum(m["metres"] for m in alone), 1)}
        summary["rounds"].append(row)
        print(f"\nround {r}: trained on {row['moments']} moments; alone it crashed on {row['crashes']} of "
              f"{len(alone)} seeds and drove {row['metres']} m (the expert {round(sum(e['metres'] for e in experts), 1)} m)",
              flush=True)
        table(experts, alone)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
        if r == args.rounds:
            break
        helped = run_many(model_drive, [(str(path.resolve()), seed, args.seconds, None, "full", tuple(args.takeover),
                                         args.stalled_seconds)
                                        for seed in args.seeds], args.workers)
        reports = [h.pop("report") for h in helped]
        new = [h for h in helped if h["steer"] is not None]
        row["takeovers"] = sum(x["takeovers"] for x in reports)
        row["model_metres_helped"] = round(sum(x["model_metres"] for x in reports), 1)
        row["crashes_helped"] = sum(1 for x in reports if x["ended"] == "crash")
        print(f"with the expert taking over: {row['takeovers']} takeovers, {row['model_metres_helped']} m by the model, "
              f"{row['crashes_helped']} crashes; {sum(len(h['steer']) for h in new)} moments added", flush=True)
        if new:
            data = {k: np.concatenate([data[k]] + [h[k] for h in new]) for k in data}
        model = train(data, args.round_epochs, args.batch, args.lr, args.out, model)
        print("fit:", fit_report(predict(model, data), data), flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))


def table(experts: list, models: list) -> None:
    print(f"\n{'seed':>5} {'world':<12} {'':6} {'ended':<10} {'metres':>7} {'mean off':>9} {'worst off':>10}  stopped at end (s)  violations / crash")
    for e, m in zip(experts, models):
        for who, r in (("expert", e), ("model", m)):
            print(f"{r['seed']:>5} {r['world']:<12} {who:6} {r['ended']:<10} {r['metres']:>7} {r['mean_off']:>9} "
                  f"{r['worst_off']:>10}  {r['stationary_end_s']:>18}  {', '.join(r['violations'])} {r['crash'] or ''}")


if __name__ == "__main__":
    main()

"""Warm-start the joint policy and measure trajectory errors on matched expert drives."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import plan
from .practice import SCENES, evaluate, extra_scenes, valid_reference


def train_forecast(base, out, scenes, val, data, encoder_path=Path("training/runs/probe/turns/base/base.pt")):
    import torch
    import torch.nn.functional as F
    from .episode import Policy, DrivingModel, batch_episodes, export_stream, imitation

    torch.manual_seed(41)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = Policy(planning=True)
    policy.load_state_dict(torch.load(base.with_suffix(".pt"), map_location="cpu", weights_only=True))
    policy.to(device)
    train = [d for d in data[:len(scenes)] if valid_reference(d["report"])]
    valid = [d for d in data[len(scenes):] if valid_reference(d["report"])]
    if len(data) != len(scenes) + len(val) or not train or not valid:
        raise ValueError("Need complete batches with valid training and validation drives")
    print("Accepted episodes", len(train), len(valid))
    (out / "scenes.json").write_text(json.dumps(dict(train=scenes, validation=val,
                                                     reports=[d["report"] for d in data]), indent=2))
    x, y = (v.to(device) for v in batch_episodes(train))
    vx, vy = (v.to(device) for v in batch_episodes(valid))
    scale = torch.tensor(plan.SCALE, device=device)
    optimizer = torch.optim.AdamW([
        dict(params=policy.plan.parameters(), lr=.002),
        dict(params=[p for k, p in policy.named_parameters() if not k.startswith("plan.")], lr=.00015),
    ])

    def future(t):
        return t[..., 3:].reshape(*t.shape[:-1], *plan.SHAPE)

    @torch.no_grad()
    def scores():
        prediction = future(policy.eval()(vx)[0]) * scale
        delta = prediction - future(vy)

        def at(seconds):
            i = np.searchsorted(plan.SECONDS, seconds)
            t = (seconds - plan.SECONDS[i-1]) / (plan.SECONDS[i] - plan.SECONDS[i-1])
            return torch.lerp(delta[..., i-1, :], delta[..., i, :], float(t)).abs()

        one, two = at(1.), at(2.)
        return dict(lateral_1s_m=one[..., 1].nanmean().item(),
                    lateral_2s_m=two[..., 1].nanmean().item(),
                    speed_2s_mps=two[..., 2].nanmean().item(),
                    path_m=delta[..., :2].norm(dim=-1).nanmean().item())

    results = {0: scores()}
    print(0, results[0])
    labels = future(y)
    for step in range(1, 501):
        pred = policy.train()(x)[0]
        loss = imitation(pred, y)
        # Weight near-term lateral accuracy in metres, in addition to the normalized multi-task loss.
        lateral = future(pred)[..., 3:10, 1] * scale[1]
        target = labels[..., 3:10, 1]
        mask = target.isfinite()
        loss = loss + .35 * F.smooth_l1_loss(lateral[mask], target[mask], beta=.2)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step % 100 == 0:
            results[step] = scores()
            print(step, results[step])
            torch.save(policy.state_dict(), out / f"step-{step}.pt")
    (out / "errors.json").write_text(json.dumps(results, indent=2))
    encoder = DrivingModel(pretrained=False)
    encoder.load_state_dict(torch.load(encoder_path, map_location="cpu", weights_only=True))
    export_stream(out / "step-500.onnx", encoder, policy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("training/runs/plan-28/round-0.onnx"))
    parser.add_argument("--encoder", type=Path, default=Path("training/runs/probe/turns/base/base.pt"))
    parser.add_argument("--out", type=Path, default=Path("training/runs/trajectory-test"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    scenes = SCENES + extra_scenes(7, 704)
    val = extra_scenes(5, 41)
    data = evaluate(args.base, scenes + val, 40, 6, expert=True)
    train_forecast(args.base, args.out, scenes, val, data, args.encoder)


if __name__ == "__main__":
    main()

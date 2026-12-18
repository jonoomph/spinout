"""Keep full clean drives alongside successful recovery demonstrations."""

import json

from .practice import SCENES, evaluate, valid_reference
from .recovery import BASE, OUT, collect


def train(data):
    episodes = [r.pop("episode") for r in data if "episode" in r]
    (OUT / "drills.json").write_text(json.dumps(data, indent=2))
    if not episodes:
        raise RuntimeError("No successful expert recoveries")
    print("Accepted", len(episodes), flush=True)
    clean = evaluate(BASE, SCENES, 40, 5, expert=True)
    import torch
    from .episode import DrivingModel, Policy, batch_episodes, export_stream, imitation

    torch.manual_seed(41)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = Policy(planning=True)
    policy.load_state_dict(torch.load(BASE.with_suffix(".pt"), map_location="cpu", weights_only=True))
    policy.to(device).train()
    anchors = [e for e in clean if valid_reference(e["report"])]
    batches = [tuple(v.to(device) for v in batch_episodes(group)) for group in (anchors, episodes)]
    opt = torch.optim.AdamW(policy.parameters(), lr=.0002)
    for step in range(1, 401):
        opt.zero_grad()
        # Equal weight to continuous driving and recoveries, independent of accepted count.
        losses = [imitation(policy(x)[0], y) for x, y in batches]
        (sum(losses) / 2).backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step % 100 == 0:
            print(step, [float(loss.detach()) for loss in losses], flush=True)
            torch.save(policy.state_dict(), OUT / f"step-{step}.pt")
    encoder = DrivingModel(pretrained=False)
    encoder.load_state_dict(torch.load("training/runs/probe/turns/base/base.pt", map_location="cpu", weights_only=True))
    export_stream(OUT / "step-400.onnx", encoder, policy)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    train(collect())

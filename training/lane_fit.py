"""Continue the same joint planner with optional vision gradients and auxiliary lane labels."""
import lightning as L
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .lane_trial import BASE, OUT, STATIONS, TRAIN, VARIANTS
from .pid_fit import Camera, Planner, Stream, export_stream, plan_loss
from .pid_plan import SIZE


def tail_maps(tail, maps):
    # Each camera uses the same final RegNet block. Keep the batch norm statistics fixed.
    images = torch.cat(maps.chunk(2, dim=1)).to(memory_format=torch.channels_last)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=images.is_cuda):
        output = tail(images.float())
    return torch.cat(output.chunk(2), dim=1).float()


def lane_loss(pred, target):
    valid = target.isfinite()
    error = F.smooth_l1_loss(pred, target.nan_to_num(), beta=.1, reduction="none")
    return error.masked_fill(~valid, 0.).sum() / valid.sum().clamp_min(1)


class Trial(L.LightningModule):
    def __init__(self, tail, name):
        super().__init__()
        self.tail = tail.requires_grad_(name in ("camera", "both"))
        self.planner = Planner(absolute_speed=True)
        self.planner.load_state_dict(torch.load(BASE / "distance.pt", map_location="cpu", weights_only=True))
        # Supervise the spatial representation before any speed, steering or memory inputs.
        self.lanes = nn.Linear(128, 3 * len(STATIONS))
        self.supervise = name in ("lanes", "both")

    def training_step(self, row, batch_idx):
        maps, state, y = row
        visual = self.planner.project(tail_maps(self.tail.eval(), maps))
        plan, _ = self.planner.recurrent(visual[None], state[None])
        loss = plan_loss(plan[0], y[:, :SIZE])
        if self.supervise:
            loss = loss + .25 * lane_loss(self.lanes(visual), y[:, SIZE:])
        if self.global_step % 50 == 0:
            print(self.global_step, float(loss.detach()), flush=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW([dict(params=self.planner.parameters(), lr=.0001),
                                  dict(params=self.lanes.parameters(), lr=.002),
                                  dict(params=self.tail.parameters(), lr=.00001)])


def train(name, epochs=5, seeds=TRAIN, folder=OUT):
    if name not in VARIANTS:
        raise ValueError(name)
    L.seed_everything(41)
    episodes = [row for seed in seeds for row in
                torch.load(OUT / f"road-{seed}.pt", mmap=True, map_location="cpu", weights_only=True)]
    camera = Camera().eval()
    trial = Trial(camera.net[-1][-1][-1], name)
    trainer = L.Trainer(max_epochs=epochs, devices=1, gradient_clip_val=1., logger=False,
                        enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False)
    loader = DataLoader(episodes, batch_size=None, shuffle=True, generator=torch.Generator().manual_seed(41))
    trainer.fit(trial, loader)
    trial.cpu().eval()
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(trial.state_dict(), folder / f"{name}.pt")
    export_stream(Stream(camera.eval(), trial.planner).eval(), folder / f"{name}.onnx", True)

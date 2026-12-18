"""One spatial readout and recurrent planner, shared ImageNet backbone for both views."""
import lightning as L
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence

from .model import vision, DrivingModel, _MEAN, _STD
from .pid_plan import SCALE, SIZE


class Camera(nn.Module):
    def __init__(self):
        super().__init__()
        base = vision()
        self.net = nn.Sequential(base.stem, base.trunk_output)
        self.register_buffer("mean", torch.tensor(_MEAN) * 255.)
        self.register_buffer("std", torch.tensor(_STD) * 255.)

    def forward(self, road, wide):
        images = torch.cat((road, wide)).float()
        x = self.net(((images - self.mean) / self.std).permute(0, 3, 1, 2))
        return torch.cat(x.chunk(2), dim=1)


class Planner(L.LightningModule):
    def __init__(self, absolute_speed=False):
        super().__init__()
        self.project = nn.Sequential(nn.Conv2d(2 * DrivingModel.FEATURES, 8, 1), nn.SiLU(),
                                     nn.Flatten(), nn.Linear(8 * 6 * 16, 128), nn.LayerNorm(128))
        self.lstm = nn.LSTM(128 + 3, 128, batch_first=True)
        self.plan = nn.Linear(128, SIZE)
        # Output stays compatible with both PID and the existing labels. With this
        # skip connection the linear layer must predict absolute speed at each tick.
        conversion = torch.zeros(SIZE)
        if absolute_speed:
            conversion[4::4] = 30. / float(SCALE[1])
        self.register_buffer("speed_conversion", conversion, persistent=False)

    def forward(self, maps, scalars, state=None):
        b, t = scalars.shape[:2]
        features = self.project(maps.float()).reshape(b, t, -1)
        h, state = self.lstm(torch.cat((features, scalars * 3), -1), state)
        return self.plan(h) - scalars[..., :1] * self.speed_conversion, state

    def training_step(self, batch, batch_idx):
        maps, scalars, y, valid = batch
        pred, _ = self(maps.flatten(0, 1), scalars)
        target = y[valid]
        err = F.smooth_l1_loss(pred[valid], target.nan_to_num(), beta=.1, reduction="none")
        err = err.masked_fill(~target.isfinite(), 0.)
        loss = err[:, :3].mean() + err[:, 3:].mean()
        if self.global_step % 100 == 0:
            print(self.global_step, float(loss.detach()), flush=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=.001)


class Stream(nn.Module):
    def __init__(self, camera, planner):
        super().__init__()
        self.camera, self.planner = camera, planner

    def forward(self, road, wide, scalars, memory):
        plan, (h, c) = self.planner(self.camera(road, wide), scalars[:, None],
                                    memory.unsqueeze(0).chunk(2, dim=2))
        return plan[:, 0], torch.cat((h[0], c[0]), 1)


def batch(rows):
    maps, scalars, targets = [pad_sequence(col, batch_first=True) for col in zip(*rows)]
    lengths = torch.tensor([len(row[0]) for row in rows], device=maps.device)
    return maps, scalars, targets, torch.arange(maps.size(1), device=maps.device)[None] < lengths[:, None]


def fit(data, folder, steps, distance=False, absolute_speed=False):
    L.seed_everything(41)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    camera = Camera().to(device).eval().requires_grad_(False)
    episodes = []
    for road, wide, values, y in data:
        images = [torch.from_numpy(v).split(32) for v in (road, wide)]
        maps = torch.cat([camera(a.to(device), b.to(device)).half() for a, b in zip(*images)])
        episodes.append((maps, torch.from_numpy(values).to(device), torch.from_numpy(y).to(device)))
    planner = Planner(absolute_speed)
    trainer = L.Trainer(max_steps=steps, devices=1, gradient_clip_val=1., logger=False,
                        enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False)
    trainer.fit(planner, DataLoader(episodes, batch_size=2, shuffle=True, collate_fn=batch))
    model = Stream(camera.cpu(), planner.cpu()).eval()
    name = "distance" if distance else "planner"
    torch.save(planner.state_dict(), folder / f"{name}.pt")
    inputs = (torch.from_numpy(road[:1]), torch.from_numpy(wide[:1]), torch.from_numpy(values[:1]),
              torch.zeros(1, 256))
    torch.onnx.export(model, inputs, str(folder / f"{name}.onnx"), external_data=False,
                      input_names=["road", "wide", "scalars", "memory"],
                      output_names=["distance_plan" if distance else "pid_plan", "next_memory"])

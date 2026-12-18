"""The driving model: two cameras and a few numbers in, steering and acceleration out.

    road, wide   (N, 192, 512, 3) uint8 RGB, as the sim draws them (``training.sim.Views``)
    scalars      (N, 12) float, as ``training.sim.scalars`` gives them
    ->  (N, 5): steer, its spread, accel, its spread, stop

``steer`` is lateral acceleration [m/s^2] (``training.sim.lateral_accel``), ``accel`` the
acceleration wanted [m/s^2], and each spread the log of the Laplace scale ``b`` of the one
before it.  ``stop`` is a logit: above 0, hold the car still.

The pictures go in as the sim gives them, so the exported file needs nothing done to them.
Each camera has a vision part of its own (RegNetY-800MF, started from torchvision's ImageNet
weights), as the same pixel points a different way in each.  This first model sees one moment
only: no memory of the moments before.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import torchvision
from torch import nn

from .sim import SCALARS

OUTPUTS = ("steer", "steer_log_b", "accel", "accel_log_b", "stop")
_MEAN = (0.485, 0.456, 0.406)       # ImageNet's, which the vision weights were trained with
_STD = (0.229, 0.224, 0.225)


def vision(pretrained: bool = True) -> nn.Module:
    weights = torchvision.models.RegNet_Y_800MF_Weights.DEFAULT if pretrained else None
    net = torchvision.models.regnet_y_800mf(weights=weights)
    net.fc = nn.Identity()
    return net


class DrivingModel(nn.Module):
    FEATURES = 784                  # what RegNetY-800MF gives without its classifier

    def __init__(self, pretrained: bool = True, hidden: int = 512) -> None:
        super().__init__()
        self.road, self.wide = vision(pretrained), vision(pretrained)
        self.register_buffer("mean", torch.tensor(_MEAN).view(1, 3, 1, 1) * 255.0, persistent=False)
        self.register_buffer("std", torch.tensor(_STD).view(1, 3, 1, 1) * 255.0, persistent=False)
        self.head = nn.Sequential(
            nn.Linear(2 * self.FEATURES + len(SCALARS), hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, len(OUTPUTS)),
        )

    def _see(self, net: nn.Module, picture: torch.Tensor) -> torch.Tensor:
        x = picture.permute(0, 3, 1, 2).float()
        return net((x - self.mean) / self.std)

    def forward(self, road: torch.Tensor, wide: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        seen = torch.cat((self._see(self.road, road), self._see(self.wide, wide), scalars.float()), dim=1)
        return self.head(seen)


def laplace(mu: torch.Tensor, log_b: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Laplace negative log likelihood, ``|y - mu| / b + log b``, over the labels that are there."""
    ok = torch.isfinite(y)
    if not ok.any():
        return mu.sum() * 0.0
    log_b = log_b.clamp(-5.0, 5.0)
    return ((y[ok] - mu[ok]).abs() * torch.exp(-log_b[ok]) + log_b[ok]).mean()


def loss(out: torch.Tensor, steer: torch.Tensor, accel: torch.Tensor, stop: torch.Tensor) -> dict:
    out = out.float()
    parts = {
        "steer": laplace(out[:, 0], out[:, 1], steer),
        "accel": laplace(out[:, 2], out[:, 3], accel),
        "stop": F.binary_cross_entropy_with_logits(out[:, 4], stop.float()),
    }
    parts["total"] = parts["steer"] + parts["accel"] + parts["stop"]
    return parts


def export(model: DrivingModel, path: str) -> None:
    """Write ``model`` as an ONNX file the sim can run (``training.sim.model_controller``)."""
    from .sim import SIZE

    width, height = SIZE
    model = model.eval().float().cpu()
    example = (torch.zeros(1, height, width, 3, dtype=torch.uint8), torch.zeros(1, height, width, 3, dtype=torch.uint8),
               torch.zeros(1, len(SCALARS)))
    torch.onnx.export(model, example, path, input_names=["road", "wide", "scalars"], output_names=["out"],
                      dynamic_axes={"road": {0: "n"}, "wide": {0: "n"}, "scalars": {0: "n"}, "out": {0: "n"}},
                      external_data=False)

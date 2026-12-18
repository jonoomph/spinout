"""Compare global pooling and a spatial readout on matched wide-camera inputs."""

import json
import torch
from torch import nn
import torch.nn.functional as F

from .plan import ROAD_SCALE
from .spatial import OUT


class RoadGeometry(nn.Module):
    def __init__(self, spatial):
        super().__init__()
        self.register_buffer("scale", torch.tensor(ROAD_SCALE))
        layers = []
        channels = 3
        for width in (24, 32, 48, 64):
            layers.extend([nn.Conv2d(channels, width, 5, 2, 2, bias=False),
                           nn.BatchNorm2d(width), nn.SiLU()])
            channels = width
        self.body = nn.Sequential(*layers)
        if spatial:
            self.pool = nn.Sequential(nn.Conv2d(64, 8, 1), nn.Flatten())
            count = 8 * 6 * 16
        else:
            self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
            count = 64
        self.head = nn.Sequential(nn.Linear(count, 96), nn.SiLU(), nn.Linear(96, 5))

    def forward(self, wide):
        x = wide.permute(0, 3, 1, 2).float()
        x = F.avg_pool2d(x, 2) / 127.5 - 1.
        return self.head(self.pool(self.body(x))) * self.scale


@torch.no_grad()
def predict(net, x):
    return torch.cat([net.eval()(v) for v in x.split(128)])


def train(training, validation, pairs, roads=36):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, y = [torch.as_tensor(v, device=device) for v in training]
    vx, vy = [torch.as_tensor(v, device=device) for v in validation]
    pairs = torch.as_tensor(pairs, device=device)
    print("Frames", len(x), len(vx), flush=True)
    results = {}
    names = ("pooled", "spatial") if roads == 36 else ("spatial96",)
    report = OUT / ("geometry.json" if roads == 36 else "geometry96.json")
    for name in names:
        torch.manual_seed(41)
        net = RoadGeometry(name != "pooled").to(device, memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=.002)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 40)
        torch.manual_seed(42)
        for epoch in range(1, 41):
            net.train()
            for idx in torch.randperm(len(x), device=device).split(96):
                target = y[idx].float()
                images = x[idx]
                # Reflect all signed measurements together with the image.
                flip = torch.rand(len(idx), device=device) < .5
                images = torch.where(flip[:, None, None, None], images.flip(2), images)
                target = torch.where(flip[:, None], -target, target)
                err = (net(images) - target) / net.scale
                loss = F.smooth_l1_loss(err, torch.zeros_like(err), beta=.15, reduction="none")
                loss = loss[:, :2].mean() + .25 * loss[:, 2:].mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            schedule.step()
            if epoch % 10 == 0:
                delta = (predict(net, vx) - vy).abs()
                response = predict(net, pairs)[:, 0].reshape(-1, 2).diff().flatten()
                results[name] = dict(offset=float(delta[:, 0].mean()), heading=float(delta[:, 1].mean().rad2deg()),
                                     curvature=float(delta[:, 2:].mean()), correct=int((response > 0).sum()),
                                     shift=float(response.quantile(.5)))
                print(name, epoch, results[name], flush=True)
        torch.save(net.cpu().state_dict(), OUT / f"{name}.pt")
        report.write_text(json.dumps(results, indent=2))

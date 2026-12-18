"""Integrate visual lane feedback into the joint recurrent driver's ONNX graph."""

import argparse

import torch
from torch import nn

from .episode import DrivingModel, Policy, Stream
from .recovery import BASE
from .sim import SCALARS, SIZE
from .spatial import OUT
from .spatial_fit import RoadGeometry
from .vision_fit import CAMERAS


def correction(state, speed, heading_only=False):
    # Left offset and leftward heading require positive (right) lateral acceleration.
    offset, heading = state[:, 0], state[:, 1]
    rate = speed * heading.sin()
    feedback = 1.8 * rate
    if not heading_only:
        feedback = feedback + 1.25 * offset
    return feedback.clamp(-4., 4.)


class Feedback(nn.Module):
    def __init__(self, driver, geometry, gain=1., heading_only=False):
        super().__init__()
        self.driver, self.geometry = driver, geometry
        self.gain = gain
        self.heading_only = heading_only

    def forward(self, road, wide, scalars, memory):
        actions, memory, features, plan = self.driver(road, wide, scalars, memory)
        state = self.geometry(wide)
        lat = actions[:, 0] + self.gain * correction(state, 30 * scalars[:, 0], self.heading_only)
        return torch.cat((lat[:, None], actions[:, 1:]), 1), memory, features, plan, state


def export(name, gain=1., heading_only=False):
    encoder = DrivingModel(pretrained=False)
    encoder.load_state_dict(torch.load(CAMERAS, map_location="cpu", weights_only=True))
    policy = Policy(planning=True)
    policy.load_state_dict(torch.load(BASE.with_suffix(".pt"), map_location="cpu", weights_only=True))
    geometry = RoadGeometry(name != "pooled")
    geometry.load_state_dict(torch.load(OUT / f"{name}.pt", map_location="cpu", weights_only=True))
    model = Feedback(Stream(encoder, policy), geometry, gain, heading_only).eval()
    suffix = "" if gain == 1 else f"-gain{gain:g}"
    if heading_only:
        suffix += "-heading"
    image = torch.zeros(1, SIZE[1], SIZE[0], 3, dtype=torch.uint8)
    inputs = (image, image, torch.zeros(1, len(SCALARS)), torch.zeros(1, 2 * policy.lstm.hidden_size))
    torch.onnx.export(model, inputs, str(OUT / f"{name}{suffix}.onnx"), external_data=False,
                      input_names=["road", "wide", "scalars", "memory"],
                      output_names=["out", "next_memory", "features", "plan", "road_state"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("pooled", "spatial", "spatial96"))
    parser.add_argument("--gain", type=float, default=1.)
    parser.add_argument("--heading-only", action="store_true")
    args = parser.parse_args()
    export(args.name, args.gain, args.heading_only)

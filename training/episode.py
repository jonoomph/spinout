"""Shared recurrent policy. Cache only fixed camera features, never recurrent state."""

import math

import lightning as L
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from .model import DrivingModel
from . import plan
from .sim import SCALARS, SIZE


class Policy(nn.Module):
    def __init__(self, hidden=128, *, planning=False, feedback=False, geometry=False):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(2 * DrivingModel.FEATURES, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.scalar_count = len(SCALARS) + (2 if feedback else 0)
        self.plan = nn.Linear(hidden, plan.SIZE) if planning else None
        self.lstm = nn.LSTM(hidden + self.scalar_count, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 3)
        self.geometry = nn.Linear(hidden, len(plan.ROAD_SCALE)) if geometry else None

    def forward(self, features, state=None):
        vision, scalars = features.split([2 * DrivingModel.FEATURES, self.scalar_count], dim=-1)
        visual = self.project(vision)
        x = torch.cat([visual, 3 * scalars], dim=-1)
        h, state = self.lstm(x, state)
        actions = self.out(h)
        if self.plan is not None:
            actions = torch.cat((actions, self.plan(h)), dim=-1)
        if self.geometry is not None:
            actions = torch.cat((actions, self.geometry(visual)), dim=-1)
        return actions, state


class Stream(nn.Module):
    """One tick of the same policy, with camera features exposed for replay."""
    def __init__(self, encoder, policy):
        super().__init__()
        self.encoder, self.policy = encoder, policy
        self.register_buffer("scale", torch.from_numpy(plan.SCALE))
        self.register_buffer("road_scale", torch.from_numpy(plan.ROAD_SCALE))

    def forward(self, road, wide, scalars, memory):
        enc = self.encoder
        features = torch.cat((enc._see(enc.road, road), enc._see(enc.wide, wide), scalars), dim=1)
        state = memory.unsqueeze(0).chunk(2, dim=2)
        raw, (h, c) = self.policy(features.unsqueeze(1), state)
        lat, accel, stop = raw[:, 0, :3].unbind(1)
        # The driver ignores the two uncertainty columns for this deterministic policy.
        zero = torch.zeros_like(lat)
        result = torch.stack((lat, zero, accel, zero, stop), 1), torch.cat((h[0], c[0]), 1), features
        if self.policy.plan is not None:
            future = raw[:, 0, 3:3+plan.SIZE].reshape(-1, *plan.SHAPE) * self.scale
            result = (*result, torch.cat((future[..., :9], future[..., 9:].sigmoid()), dim=-1))
        if self.policy.geometry is not None:
            result = (*result, raw[:, 0, -len(plan.ROAD_SCALE):] * self.road_scale)
        return result


def export_stream(path, encoder, policy):
    width, height = SIZE
    picture = torch.zeros(1, height, width, 3, dtype=torch.uint8)
    example = (picture, picture, torch.zeros(1, policy.scalar_count), torch.zeros(1, 2 * policy.lstm.hidden_size))
    stream = Stream(encoder, policy).cpu().eval()
    outputs = ["out", "next_memory", "features"]
    if policy.plan is not None:
        outputs.append("plan")
    if policy.geometry is not None:
        outputs.append("road_state")
    torch.onnx.export(stream, example, str(path), input_names=["road", "wide", "scalars", "memory"],
                      output_names=outputs, external_data=False)


def batch_episodes(episodes):
    """Right pad independent drives. Model-driven prefixes provide context only."""
    x, targets = zip(*[(torch.from_numpy(e["x"]), torch.from_numpy(e["y"])) for e in episodes])
    return pad_sequence(x, batch_first=True), pad_sequence(targets, batch_first=True, padding_value=math.nan)


def imitation(predictions, targets):
    valid = targets[..., :3].isfinite().all(dim=-1)
    out, y = predictions[valid], targets[valid]
    loss = (F.smooth_l1_loss(out[:, :2], y[:, :2], beta=0.1)
            + 0.2 * F.binary_cross_entropy_with_logits(out[:, 2], y[:, 2], pos_weight=out.new_tensor(5.0)))

    if out.size(-1) == 3:
        return loss
    future = out[:, 3:].reshape(-1, *plan.SHAPE)
    labels = y[:, 3:].reshape_as(future) / out.new_tensor(plan.SCALE)
    mask = labels[..., :9].isfinite()
    geometry = F.smooth_l1_loss(future[..., :9][mask], labels[..., :9][mask], beta=.05)
    present = F.binary_cross_entropy_with_logits(future[..., 9:], labels[..., 9:])
    return loss + geometry + .05 * present


class Learner(L.LightningModule):
    def __init__(self, policy, lr):
        super().__init__()
        self.policy, self.lr = policy, lr

    def training_step(self, batch, _):
        x, y = batch
        return imitation(self.policy(x)[0], y)

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.lr)


def fit(policy, episodes, steps, lr):
    # Export switches the recurrent layer to evaluation mode. cuDNN needs
    # training mode during the forward pass to retain its backward buffers.
    policy.train()
    loader = DataLoader(episodes, batch_size=min(8, len(episodes)), shuffle=True, collate_fn=batch_episodes)
    trainer = L.Trainer(max_steps=steps, accelerator="auto", devices=1, gradient_clip_val=1.,
                        logger=False, enable_checkpointing=False, enable_progress_bar=False,
                        enable_model_summary=False)
    trainer.fit(Learner(policy, lr), loader)
    return policy.cpu().eval()

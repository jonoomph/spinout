"""Shared recurrent policy. Cache only fixed camera features, never recurrent state."""

import math

import lightning as L
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from .model import DrivingModel
from .sim import SCALARS, SIZE


class Policy(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(2 * DrivingModel.FEATURES, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.lstm = nn.LSTM(hidden + len(SCALARS), hidden, batch_first=True)
        self.out = nn.Linear(hidden, 3)

    def forward(self, features, state=None):
        vision, scalars = features.split([2 * DrivingModel.FEATURES, len(SCALARS)], dim=-1)
        x = torch.cat([self.project(vision), 3 * scalars], dim=-1)
        h, state = self.lstm(x, state)
        return self.out(h), state


class Stream(nn.Module):
    """One tick of the same policy, with camera features exposed for replay."""
    def __init__(self, encoder, policy):
        super().__init__()
        self.encoder, self.policy = encoder, policy

    def forward(self, road, wide, scalars, memory):
        enc = self.encoder
        features = torch.cat((enc._see(enc.road, road), enc._see(enc.wide, wide), scalars), dim=1)
        state = memory.unsqueeze(0).chunk(2, dim=2)
        raw, (h, c) = self.policy(features.unsqueeze(1), state)
        lat, accel, stop = raw[:, 0].unbind(1)
        # The driver ignores the two uncertainty columns for this deterministic policy.
        zero = torch.zeros_like(lat)
        return torch.stack((lat, zero, accel, zero, stop), 1), torch.cat((h[0], c[0]), 1), features


def export_stream(path, encoder, policy):
    width, height = SIZE
    picture = torch.zeros(1, height, width, 3, dtype=torch.uint8)
    example = (picture, picture, torch.zeros(1, len(SCALARS)), torch.zeros(1, 2 * policy.lstm.hidden_size))
    stream = Stream(encoder, policy).cpu().eval()
    torch.onnx.export(stream, example, str(path), input_names=["road", "wide", "scalars", "memory"],
                      output_names=["out", "next_memory", "features"], external_data=False)


def batch_episodes(episodes):
    """Right pad independent drives. Model-driven prefixes provide context only."""
    x, targets = zip(*[(torch.from_numpy(e["x"]), torch.from_numpy(e["y"])) for e in episodes])
    return pad_sequence(x, batch_first=True), pad_sequence(targets, batch_first=True, padding_value=math.nan)


def imitation(predictions, targets):
    valid = targets.isfinite().all(dim=-1)
    out, y = predictions[valid], targets[valid]
    return (F.smooth_l1_loss(out[:, :2], y[:, :2], beta=0.1)
            + 0.2 * F.binary_cross_entropy_with_logits(out[:, 2], y[:, 2], pos_weight=out.new_tensor(5.0)))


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

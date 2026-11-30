"""Placeholder policy/value networks of plausible size, for throughput benchmarks.

Not the final architecture: they only need realistic compute per decision.
"""
from __future__ import annotations

import torch
from torch import nn

REGION_FEATURES = 46
GLOBAL_FEATURES = 113


class MlpPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 512):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.pi = nn.Linear(hidden, act_dim)
        self.v = nn.Linear(hidden, 1)

    def forward(self, obs: torch.Tensor):
        h = self.body(obs)
        return self.pi(h), self.v(h).squeeze(-1)


class RegionTransformerPolicy(nn.Module):
    """Regions as tokens (+1 global token), transformer encoder, pooled heads."""

    def __init__(self, obs_dim: int, act_dim: int, d: int = 128, layers: int = 3, heads: int = 4):
        super().__init__()
        self.R = (obs_dim - GLOBAL_FEATURES) // REGION_FEATURES
        self.region_in = nn.Linear(REGION_FEATURES, d)
        self.global_in = nn.Linear(GLOBAL_FEATURES, d)
        self.pos = nn.Parameter(torch.zeros(self.R + 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, batch_first=True, dropout=0.0)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.pi = nn.Linear(d, act_dim)
        self.v = nn.Linear(d, 1)

    def forward(self, obs: torch.Tensor):
        b = obs.shape[0]
        regions = obs[:, : self.R * REGION_FEATURES].reshape(b, self.R, REGION_FEATURES)
        glob = obs[:, self.R * REGION_FEATURES:]
        tokens = torch.cat([self.global_in(glob).unsqueeze(1), self.region_in(regions)], dim=1) + self.pos
        h = self.encoder(tokens)[:, 0]
        return self.pi(h), self.v(h).squeeze(-1)


def masked_sample(logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    logits = logits.masked_fill(~masks, float("-inf"))
    return torch.distributions.Categorical(logits=logits).sample()


def param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

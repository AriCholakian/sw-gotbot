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


class AgotPolicy(nn.Module):
    """Policy/value network used for training.

    Regions (and one global token) go through a transformer encoder. Logits
    for REGION action slots come from each region's own token (so "march to X"
    is tied to region X's representation); all other slots, and the value,
    come from the global token, which attends to the whole board including the
    flagged context region.
    """

    def __init__(self, obs_dim: int, act_dim: int, region_offset: int, d: int = 128, layers: int = 3, heads: int = 4):
        super().__init__()
        self.R = (obs_dim - GLOBAL_FEATURES) // REGION_FEATURES
        self.region_offset = region_offset
        self.region_in = nn.Linear(REGION_FEATURES, d)
        self.global_in = nn.Linear(GLOBAL_FEATURES, d)
        self.pos = nn.Parameter(torch.randn(self.R + 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=4 * d, batch_first=True, dropout=0.0, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.pi_global = nn.Linear(d, act_dim)
        self.pi_region = nn.Linear(d, 1)
        self.v = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        # Small initial logits: start near-uniform over legal actions.
        nn.init.zeros_(self.pi_global.bias)
        nn.init.normal_(self.pi_global.weight, std=0.01)
        nn.init.normal_(self.pi_region.weight, std=0.01)

    def forward(self, obs: torch.Tensor):
        b = obs.shape[0]
        regions = obs[:, : self.R * REGION_FEATURES].reshape(b, self.R, REGION_FEATURES)
        glob = obs[:, self.R * REGION_FEATURES:]
        tokens = torch.cat([self.global_in(glob).unsqueeze(1), self.region_in(regions)], dim=1) + self.pos
        h = self.norm(self.encoder(tokens))
        g = h[:, 0]
        logits = self.pi_global(g)
        region_logits = self.pi_region(h[:, 1:]).squeeze(-1)
        logits = torch.cat([logits[:, : self.region_offset],
                            logits[:, self.region_offset: self.region_offset + self.R] + region_logits,
                            logits[:, self.region_offset + self.R:]], dim=1)
        return logits, self.v(g).squeeze(-1)


def masked_logits(logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~masks, torch.finfo(logits.dtype).min)
